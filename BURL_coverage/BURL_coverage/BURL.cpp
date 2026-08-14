#include "Msg.hpp"
#include "MultivariateBrownianMotionV2.hpp"
#include "Node.hpp"
#include "Parameter.hpp"
#include "ParameterIntraspecificMean.hpp"
#include "ParameterTree.hpp"
#include "BURL.hpp"
#include "Probability.hpp"
#include "RandomVariable.hpp"
#include "ThreadPool.hpp"
#include "TipModelV2.hpp"
#include "Tree.hpp"
#include "UserSettings.hpp"

#include <iostream>
#include <limits>
#include <string>
#include <vector>

BURL::BURL(Tree* backbone, std::vector<std::string> datRN, Eigen::MatrixXd* dat) : MultivariateBrownianMotionV2(),
    updatedTipModel(nullptr),
    fixedTree(*backbone),
    sweepRemaining(0),
    lastMove(MOVE_EVO_VCV),
    jointVcvProbability(0.25),
    jointMeanProbability(0.25),
    tipMoveProbability(0.25),
    evoLogDet(0.0),
    evoLogDetSaved(0.0),
    treeLnP(0.0),
    lnIWnormConst(0.0),
    evoLnLCached(0.0),
    evoLnLAccepted(0.0),
    evoLnPCached(0.0),
    evoLnPAccepted(0.0),
    evoLnLDirty(true),
    evoLnPDirty(true),
    tipMeanMoved(false),
    updateTipsOn(true),
    pool(nullptr),
    savedTipIdx(-1){

    UserSettings& settings = UserSettings::userSettings();
    if(settings.getWithIntraspecific() == false)
        updateTipsOn = false;
    withPhylo = settings.getWithPhylogeny();

    fixedTree = Tree(*backbone);

    // First pass: identify tips to drop
    std::vector<std::string> toDrop;
    for(Node* n : fixedTree.getDownPassSequence()){
        if(n->getIsTip()){
            bool found = false;
            for(const std::string& s : datRN){
                if(s == n->getName()){
                    found = true;
                    break;
                }
            }
            if(!found){
                toDrop.push_back(n->getName());
            }
        }
    }

    for(const std::string& name : toDrop){
        std::cout << "dropping " << name << std::endl;
        fixedTree.dropTip(name);
    }

    fixedTree.reindexNodes();
    fixedTree.initializeDownPassSequence();

    std::unordered_map<std::string, int> nodeIdxByName;
    for(Node* n : fixedTree.getDownPassSequence()){
        if(n->getIsTip()){
            for(const std::string& s : datRN){
                if(s == n->getName()){
                    nodeIdxByName.insert({s, n->getIndex()});
                    break;
                }
            }
        }
    }

    //----------Data wrangling-------//
    std::map<std::string, Eigen::MatrixXd> tipMatrices;
    for(int i = 0; i < datRN.size(); i++){
        std::string taxName = datRN[i];
        Eigen::MatrixXd datRow = dat->row(i);
        if (tipMatrices.find(taxName) == tipMatrices.end()) {
            tipMatrices.insert({taxName, datRow});
        } else {
            Eigen::MatrixXd& tipDat = tipMatrices[taxName];
            tipDat.conservativeResize(tipDat.rows() + 1, Eigen::NoChange);
            tipDat.row(tipDat.rows() - 1) = datRow;
        }
    }

    if(settings.getLogTransformData() == true)
        for(auto& s : tipMatrices)
            s.second = s.second.array().log();

    tipNames.reserve(tipMatrices.size());
    tipModels.reserve(tipMatrices.size());

    for(auto& s : tipMatrices){
        tipNames.push_back(s.first);

        TipModelV2* newTipModel = nullptr;
        if(settings.getWithIntraspecific() == false){
            Eigen::MatrixXd mean = Eigen::MatrixXd::Zero(1, s.second.cols());
            Eigen::VectorXi nObserved = Eigen::VectorXi::Zero(s.second.cols());
            for(int i = 0; i < s.second.rows(); i++){
                for(int j = 0; j < s.second.cols(); j++){
                    if(!std::isnan(s.second(i,j))){
                        mean(0, j) += s.second(i,j);
                        nObserved(j)++;
                    }
                }
            }
            for(int j = 0; j < s.second.cols(); j++){
                if(nObserved(j) == 0)
                    Msg::error("Taxon " + s.first + " has no observed values for trait " + std::to_string(j) + "; cannot compute a species mean");
                mean(0, j) /= (double)nObserved(j);
            }
            newTipModel = new TipModelV2(s.first, mean, this);
        }else{
            newTipModel = new TipModelV2(s.first, s.second, this);
        }
        tipModels.push_back(newTipModel);   // tipModels[k] now guaranteed to correspond to tipNames[k]
    }

    // resolve node indices in the same order as tipNames/tipModels
    tipNodeIdxs.resize(tipNames.size());
    for(int idx = 0; idx < (int)tipNames.size(); idx++){
        auto it = nodeIdxByName.find(tipNames[idx]);
        if(it == nodeIdxByName.end())
            Msg::error("Could not find tree node index for taxon " + tipNames[idx]);
        tipNodeIdxs[idx] = it->second;
    }

    tipMeansConcat.resize(tipModels.size(), dat->cols());
    for(int idx = 0; idx < (int)tipModels.size(); idx++)
        tipMeansConcat.row(idx) = tipModels[idx]->getTipMean();

    //mvBM set up
    MultivariateBrownianMotionV2::addData(tipNames, &tipMeansConcat);
    MultivariateBrownianMotionV2::setTree(&fixedTree);

    if((int)tipModels.size() != fixedTree.getNumTaxa())
        Msg::error("diff # of tip models instantiated from taxa");

    // ================= efficiency set-up =================================

    // Only taxa with more than one observation have anything to update.
    // Proposing to a single-observation taxon was a guaranteed wasted cycle.
    for(int idx = 0; idx < (int)tipModels.size(); idx++){
        if(tipModels[idx]->hasIntraspecificParameters() == true){
            updatableTips.push_back(tipModels[idx]);
            updatableTipNodeIdxs.push_back(tipNodeIdxs[idx]);
        }
    }

    if(updatableTips.empty() == true){
        updateTipsOn = false;
    }else{
        // the intraspecific VCVs and means are now redrawn as joint Gibbs
        // blocks, so take both per-tip moves out of the within-tip mixture
        for(TipModelV2* t : updatableTips){
            t->disableVarianceMove();
            t->disableMeanMove();
        }
    }

    // What is left in a taxon's own mixture is the missing-data imputation,
    // and only taxa that have missing data have any. Proposing MOVE_TIP to a
    // completely observed taxon would now be a move with nothing to move.
    for(int idx = 0; idx < (int)tipModels.size(); idx++){
        if(tipModels[idx]->hasWithinTipMoves() == true){
            withinTipMoveTips.push_back(tipModels[idx]);
            withinTipMoveNodeIdxs.push_back(tipNodeIdxs[idx]);
        }
    }
    if(withinTipMoveTips.empty() == true){
        // no imputation to do: split the cycles over the three Gibbs blocks
        tipMoveProbability   = 0.0;
        jointVcvProbability  = 1.0 / 3.0;
        jointMeanProbability = 1.0 / 3.0;
    }

    // Buffers and constants for the evolutionary layer.
    evoChol.resize(numberOfTraits, numberOfTraits);
    evoCholSaved.resize(numberOfTraits, numberOfTraits);
    evoVcvSaved.resize(numberOfTraits, numberOfTraits);
    evoBartlett.resize(numberOfTraits, numberOfTraits);
    evoScratch.resize(numberOfTraits, numberOfTraits);
    evoPsiNCholLower.resize(numberOfTraits, numberOfTraits);
    lnPScratch.resize(numberOfTraits, numberOfTraits);
    psiCholLower  = psi.llt().matrixL();
    lnIWnormConst = Probability::InverseWishart::lnNormalizingConstant(psi, dof);

    // Buffers for the mean full conditional.
    evoVcvInverse.resize(numberOfTraits, numberOfTraits);
    meanPrecision.resize(numberOfTraits, numberOfTraits);
    meanDataPrecision.resize(numberOfTraits, numberOfTraits);
    meanRhs.resize(numberOfTraits);
    meanDraw.resize(numberOfTraits);
    meanNoise.resize(numberOfTraits);
    phyloNeighborSum.resize(numberOfTraits);

    updatedParameter = nullptr;

    // BUG FIX: the contrasts were never instantiated before the first
    // accepted tip-mean move, so the first evolutionary likelihoods (and the
    // first evolutionary VCV Gibbs draws) were computed from an empty
    // contrast matrix. Build them once, here.
    MultivariateBrownianMotionV2::instantiateIndependentContrasts();

    // Needs branchLength[] and dpseq, which the contrast pass above fills in,
    // so it has to come after it.
    buildPhylogeneticPrecision();

    refreshEvoFactorization();
    treeLnP        = treeParam->lnProbability();
    evoLnLCached   = evoLnLikelihood();
    evoLnLAccepted = evoLnLCached;
    evoLnPCached   = evoLnPriorProbability();
    evoLnPAccepted = evoLnPCached;
    evoLnLDirty    = false;
    evoLnPDirty    = false;
    evoVcvSaved    = varianceCovarianceMatrix;
    evoCholSaved   = evoChol;
    evoLogDetSaved = evoLogDet;
}

BURL::~BURL(void){
    if(pool != nullptr)
        delete pool;
    for(TipModelV2* t : tipModels)
        delete t;
}

/* Spin up a pool for the joint VCV sweep. n <= 1 keeps everything serial.
   Only worth doing when you have idle cores: with MCMCMC running one chain
   per thread the cores are already busy and this will slow you down. */
void BURL::setNumberOfThreads(int n){
    if(pool != nullptr){
        delete pool;
        pool = nullptr;
    }
    numThreads = n;
    if(n > 1 && updatableTips.size() > 1)
        pool = new ThreadPool(n);
}

double BURL::lnLikelihood(void){
    //CANNOT CACHE THE WHOLE LNL BECAUSE TIP MEANS CHANGE, but the two halves
    //can be cached separately: the evolutionary term only depends on the
    //contrasts and the evolutionary VCV, so it is untouched by a within-tip
    //Gibbs draw, and each tip caches its own term behind a dirty flag.
    double lnl = 0.0;

    if(withPhylo == true){
        if(evoLnLDirty == true){
            evoLnLCached = evoLnLikelihood();
            evoLnLDirty  = false;
        }
        lnl += evoLnLCached;
    }

    for(TipModelV2* t : tipModels)
        lnl += t->lnLikelihood();
    return lnl;
}

double BURL::lnPriorProbability(void){
    // The tree is fixed and the BM prior on the tip means is part of the
    // contrast likelihood, so the evolutionary prior only moves when the
    // evolutionary VCV is redrawn.
    if(evoLnPDirty == true){
        evoLnPCached = evoLnPriorProbability();
        evoLnPDirty  = false;
    }
    double lnp = evoLnPCached;

    for(TipModelV2* t : tipModels)
        lnp += t->lnPriorProbability();
    return lnp;
}

double BURL::evoLnLikelihood(void){
    scratch.leftCols(numContrasts) = contrasts.leftCols(numContrasts);
    evoChol.triangularView<Eigen::Lower>().solveInPlace(scratch.leftCols(numContrasts));
    const double traceSum = scratch.leftCols(numContrasts).squaredNorm();

    cachedLnL = -0.5 * numberOfInternalNodes * (numberOfTraits * log2Pi + evoLogDet) - 0.5 * traceSum;
    return cachedLnL;
}

double BURL::evoLnPriorProbability(void){
    cachedLnP = treeLnP + Probability::InverseWishart::lnPdfFromCholesky(evoChol, evoLogDet, psiCholLower, dof, lnIWnormConst, lnPScratch);
    return cachedLnP;
}

void BURL::refreshEvoFactorization(void){
    lltEvo.compute(varianceCovarianceMatrix);
    if(lltEvo.info() != Eigen::Success){
        // an occasional ill-conditioned draw should not kill a long run
        const double scale = varianceCovarianceMatrix.diagonal().cwiseAbs().mean();
        double jitter = 1e-12 * (scale > 0.0 ? scale : 1.0);
        for(int attempt = 0; attempt < 5 && lltEvo.info() != Eigen::Success; attempt++){
            varianceCovarianceMatrix.diagonal().array() += jitter;
            lltEvo.compute(varianceCovarianceMatrix);
            jitter *= 100.0;
        }
        if(lltEvo.info() != Eigen::Success)
            Msg::error("evolutionary VCV is not positive definite");
    }
    evoChol   = lltEvo.matrixL();
    evoLogDet = 2.0 * evoChol.diagonal().array().log().sum();
}

/* Gibbs draw of the evolutionary VCV. Same full conditional as
   MultivariateBrownianMotionV2::updateVarianceCovarianceMatrix(), but:
     - no redundant instantiateIndependentContrasts() (the tree is fixed and
       the tip data has not moved since the contrasts were last built),
     - no psiN.inverse() and no inverse of the Wishart draw (Bartlett form),
     - the Cholesky factor and log-determinant are kept for the likelihood
       and the prior instead of being recomputed by each of them. */
void BURL::drawEvolutionaryVcv(void){
    RandomVariable& rng = RandomVariable::randomVariableInstance();

    evoVcvSaved    = varianceCovarianceMatrix;
    evoCholSaved   = evoChol;
    evoLogDetSaved = evoLogDet;

    contrastScatterMatrix.setZero();
    contrastScatterMatrix.selfadjointView<Eigen::Lower>().rankUpdate(contrasts.leftCols(numContrasts));
    psiN = contrastScatterMatrix.selfadjointView<Eigen::Lower>();
    psiN += psi;

    lltEvoPsiN.compute(psiN);
    if(lltEvoPsiN.info() != Eigen::Success)
        Msg::error("posterior scale matrix for the evolutionary VCV is not positive definite");
    evoPsiNCholLower = lltEvoPsiN.matrixL();

    Probability::InverseWishart::bartlettFactor(&rng, evoBartlett, dof + numContrasts);
    Probability::InverseWishart::rvFromBartlett(varianceCovarianceMatrix, evoScratch, evoPsiNCholLower, evoBartlett);

    refreshEvoFactorization();
}

/* Sigma_i | mu_i, Y_i is conditionally independent across taxa (it depends on
   neither the evolutionary VCV nor any other taxon), so redrawing all of them
   at once is an exact blocked Gibbs step - acceptance probability one.
   Previously a given taxon's VCV was proposed only once in roughly 90 cycles;
   now every taxon is redrawn on every sweep, which is where most of the
   mixing improvement comes from. Phase 1 consumes the RNG on this thread;
   phase 2 is pure linear algebra and can be farmed out. */
double BURL::jointVarianceSweep(void){
    RandomVariable& rng = RandomVariable::randomVariableInstance();

    for(TipModelV2* t : updatableTips)
        t->drawVarianceBartlett(&rng);

    if(pool != nullptr){
        {
            std::lock_guard<std::mutex> lk(sweepMutex);
            sweepRemaining = (int)updatableTips.size();
        }
        for(TipModelV2* t : updatableTips){
            TipModelV2* tip = t;
            pool->enqueue([this, tip]{
                tip->completeVarianceDraw();
                {
                    std::lock_guard<std::mutex> lk(this->sweepMutex);
                    this->sweepRemaining--;
                }
                this->sweepCv.notify_one();
            });
        }
        std::unique_lock<std::mutex> lk(sweepMutex);
        sweepCv.wait(lk, [this]{ return this->sweepRemaining == 0; });
    }else{
        for(TipModelV2* t : updatableTips)
            t->completeVarianceDraw();
    }

    return std::numeric_limits<double>::max();
}

/* The contrast likelihood is, exactly,
       -1/2 tr[Sigma_evo^-1 M' Q M] - (N-1)/2 log|Sigma_evo| + const
   with M the N x p matrix of tip means and
       Q = C^-1 - C^-1 1 1' C^-1 / (1' C^-1 1),
   C the phylogenetic covariance (shared root-to-MRCA path length). Q is what
   is left of C^-1 after the root state has been integrated out under the flat
   prior that Felsenstein's contrasts imply, so Q1 = 0 and Q has rank N-1.

   Building it once buys the mean sweep its conditional prior for free: the
   Kronecker structure means tip i's conditional variance is the *scalar*
   1/Q_ii times Sigma_evo, and its conditional mean is a weighted average of
   every other tip mean with weights -Q_ij/Q_ii that sum to one. No pruning
   pass, no per-tip tree surgery.

   The tree is fixed for the whole run (setTree() in the constructor), so this
   runs exactly once. */
void BURL::buildPhylogeneticPrecision(void){
    const int nTips = numberOfTips;
    if(nTips < 2)
        Msg::error("need at least two taxa to condition a tip mean on its relatives");

    int maxNodeIndex = 0;
    for(Node* n : dpseq)
        maxNodeIndex = std::max(maxNodeIndex, n->getIndex());
    std::vector<std::vector<int>> descendantTips(maxNodeIndex + 1);

    Eigen::MatrixXd phyloVcv = Eigen::MatrixXd::Zero(nTips, nTips);

    // dpseq is a postorder, so a node's descendants are always finished first.
    for(Node* n : dpseq){
        const int nIdx = n->getIndex();
        if(n->getIsTip() == true){
            // Tree::reindexNodes() numbers the tips 0..nTips-1 before any
            // internal node, and tipData relies on the same thing.
            if(nIdx >= nTips)
                Msg::error("tip node index " + std::to_string(nIdx) + " out of range; tips must be indexed before internal nodes");
            descendantTips[nIdx].push_back(nIdx);
        }else{
            for(Node* d : n->getDescendants()){
                const std::vector<int>& below = descendantTips[d->getIndex()];
                descendantTips[nIdx].insert(descendantTips[nIdx].end(), below.begin(), below.end());
            }
        }

        // the branch above n is shared by every pair of tips below n
        if(n != root){
            const double bl = branchLength[nIdx];
            for(int a : descendantTips[nIdx])
                for(int b : descendantTips[nIdx])
                    phyloVcv(a, b) += bl;
        }
    }

    Eigen::LLT<Eigen::MatrixXd> lltC(phyloVcv);
    if(lltC.info() != Eigen::Success)
        Msg::error("phylogenetic covariance matrix is not positive definite; are two tips separated by zero-length branches?");

    Eigen::MatrixXd cInv    = lltC.solve(Eigen::MatrixXd::Identity(nTips, nTips));
    Eigen::VectorXd cInvOne = cInv.rowwise().sum();
    const double    a       = cInvOne.sum();
    if(a <= 0.0)
        Msg::error("degenerate phylogenetic covariance matrix");

    phyloPrecision = cInv;
    phyloPrecision.noalias() -= (cInvOne * cInvOne.transpose()) / a;

    for(int k : updatableTipNodeIdxs)
        if(phyloPrecision(k, k) <= 0.0)
            Msg::error("nonpositive conditional precision for a tip mean; the tree is degenerate");
}

/* Exact Gibbs sweep over the intraspecific means.

   For taxon i with n_i observations, completed data Y_i and intraspecific VCV
   Sigma_i, the likelihood contributes a Gaussian kernel in mu_i with precision
   n_i Sigma_i^-1 centred at ybar_i, and the Brownian motion prior contributes
   one with precision Q_ii Sigma_evo^-1 centred at the conditional expectation
   of tip i given every other tip. Multiplying,

       Lambda_i = n_i Sigma_i^-1 + Q_ii Sigma_evo^-1
       b_i      = n_i Sigma_i^-1 ybar_i - Sigma_evo^-1 sum_{j!=i} Q_ij mu_j
       mu_i     ~ MVN(Lambda_i^-1 b_i, Lambda_i^-1)

   (the Q_ii cancels out of the linear term, which is why no division by it
   appears below). This replaces a random-walk proposal whose step size had to
   be tuned down as n_i grew - precisely the taxa, like modern humans, where
   the conditional is tightest and the old sampler mixed worst.

   The scan is sequential by construction: each conditional is on the *current*
   values of the other means, which is why, unlike the VCV sweep, this cannot
   be farmed out to the pool. Reading the neighbours out of tipData rather than
   out of the tip models keeps the evolutionary layer in step as we go, and
   costs nothing since single-observation taxa keep their fixed means there. */
double BURL::jointMeanSweep(void){
    RandomVariable& rng = RandomVariable::randomVariableInstance();

    if(withPhylo == true){
        // Sigma_evo^-1 from the factor refreshEvoFactorization() already built
        evoVcvInverse.setIdentity();
        evoChol.triangularView<Eigen::Lower>().solveInPlace(evoVcvInverse);
        evoChol.transpose().triangularView<Eigen::Upper>().solveInPlace(evoVcvInverse);
    }

    for(int k = 0; k < (int)updatableTips.size(); k++){
        TipModelV2*  tip     = updatableTips[k];
        const int    nodeIdx = updatableTipNodeIdxs[k];
        const double nObs    = (double)tip->getNumObservations();

        // ---- data half: n Sigma^-1 and n Sigma^-1 ybar -------------------
        meanDataPrecision.setIdentity();
        const Eigen::MatrixXd& L = tip->getVarianceCholeskyLower();
        L.triangularView<Eigen::Lower>().solveInPlace(meanDataPrecision);
        L.transpose().triangularView<Eigen::Upper>().solveInPlace(meanDataPrecision);
        meanDataPrecision *= nObs;

        meanPrecision     = meanDataPrecision;
        meanRhs.noalias() = meanDataPrecision * tip->getDataMean();

        // ---- Brownian motion half ----------------------------------------
        if(withPhylo == true){
            const double qii = phyloPrecision(nodeIdx, nodeIdx);

            phyloNeighborSum.setZero();
            for(int j = 0; j < numberOfTips; j++){
                if(j == nodeIdx)
                    continue;
                const double qij = phyloPrecision(nodeIdx, j);
                if(qij != 0.0)
                    phyloNeighborSum.noalias() += qij * MultivariateBrownianMotionV2::tipData.row(j).transpose();
            }

            meanPrecision.noalias() += qii * evoVcvInverse;
            meanRhs.noalias()       -= evoVcvInverse * phyloNeighborSum;
        }

        // ---- draw ---------------------------------------------------------
        // With Lambda = L L', mu = L^-T (L^-1 b + z) has mean Lambda^-1 b and
        // covariance L^-T L^-1 = Lambda^-1. One forward solve, one back solve,
        // and never an explicit Lambda^-1.
        lltMeanPrecision.compute(meanPrecision);
        if(lltMeanPrecision.info() != Eigen::Success)
            Msg::error("full conditional precision for an intraspecific mean is not positive definite");

        meanDraw = meanRhs;
        lltMeanPrecision.matrixL().solveInPlace(meanDraw);
        for(int i = 0; i < numberOfTraits; i++)
            meanNoise(i) = Probability::Normal::rv(&rng);
        meanDraw += meanNoise;
        lltMeanPrecision.matrixU().solveInPlace(meanDraw);

        tip->setMean(meanDraw);
        MultivariateBrownianMotionV2::tipData.row(nodeIdx) = meanDraw;
    }

    // one contrast pass for the whole sweep instead of one per taxon
    MultivariateBrownianMotionV2::instantiateIndependentContrasts();
    evoLnLDirty = true;

    return std::numeric_limits<double>::max();
}

std::vector<std::string> BURL::getParameterNames(void){
    std::vector<std::string> parmNames = MultivariateBrownianMotionV2::getParameterNames();
    for(TipModelV2* t : tipModels){
        std::vector<std::string> n = t->getParameterNames();
        parmNames.insert(parmNames.end(), n.begin(), n.end());
    }
    return parmNames;
}

std::vector<double> BURL::getParameterString(void){
    parmValues = MultivariateBrownianMotionV2::getParameterString();
    for(TipModelV2* t : tipModels){
        scratchVec = t->getParameterString();
        parmValues.insert(parmValues.end(), scratchVec.begin(), scratchVec.end());
    }
    return parmValues;
}

void BURL::print(void){
    for(TipModelV2* t : tipModels)
        t->print();
    std::cout << "\n";
}

double BURL::update(void){
    RandomVariable& rng = RandomVariable::randomVariableInstance();

    if(updateTipsOn == true){
        const double u = rng.uniformRv();

        if(u < jointVcvProbability){
            lastMove = MOVE_JOINT_VCV;
            return jointVarianceSweep();
        }

        if(u < jointVcvProbability + jointMeanProbability){
            lastMove = MOVE_JOINT_MEAN;
            return jointMeanSweep();
        }

        if(withinTipMoveTips.empty() == false &&
           u < jointVcvProbability + jointMeanProbability + tipMoveProbability){
            lastMove     = MOVE_TIP;
            tipMeanMoved = false;

            int drawIdx = (int)(rng.uniformRv() * withinTipMoveTips.size());
            if(drawIdx >= (int)withinTipMoveTips.size())
                drawIdx = (int)withinTipMoveTips.size() - 1;

            updatedTipModel = withinTipMoveTips[drawIdx];
            const double hr = updatedTipModel->update();

            // A within-tip Gibbs draw (VCV or missing-data imputation) leaves
            // the tip mean alone, so the tip data, the contrasts and the
            // evolutionary likelihood are all still valid. Skipping the
            // contrast pass here is worth roughly a full tree traversal plus
            // one evolutionary likelihood evaluation per such move.
            if(updatedTipModel->lastMoveChangedTipMean() == false)
                return hr;

            tipMeanMoved    = true;
            savedTipIdx     = withinTipMoveNodeIdxs[drawIdx];
            savedTipDataRow = MultivariateBrownianMotionV2::tipData.row(savedTipIdx);
            MultivariateBrownianMotionV2::tipData.row(savedTipIdx) = updatedTipModel->getTipMean();
            MultivariateBrownianMotionV2::instantiateIndependentContrasts();
            evoLnLDirty = true;
            return hr;
        }
    }

    // Evolutionary VCV. NOTE: this deliberately does not call
    // MultivariateBrownianMotionV2::update(); BURL always runs on a fixed
    // tree (setTree() above), so the tree branch of that function is dead and
    // its instantiateIndependentContrasts() call is redundant work.
    lastMove = MOVE_EVO_VCV;
    drawEvolutionaryVcv();
    evoLnLDirty = true;
    evoLnPDirty = true;
    return std::numeric_limits<double>::max();
}

void BURL::updateForAcceptance(void){
    switch(lastMove){
        case MOVE_JOINT_VCV:
            for(TipModelV2* t : updatableTips)
                t->commitVarianceDraw();
            break;
        case MOVE_JOINT_MEAN:
            for(TipModelV2* t : updatableTips)
                t->commitMeanDraw();
            evoLnLAccepted = evoLnLCached;
            break;
        case MOVE_TIP:
            updatedTipModel->updateForAcceptance();
            if(tipMeanMoved == true)
                evoLnLAccepted = evoLnLCached;
            break;
        case MOVE_EVO_VCV:
            evoLnLAccepted = evoLnLCached;
            evoLnPAccepted = evoLnPCached;
            break;
    }
}

void BURL::updateForRejection(void){
    switch(lastMove){
        case MOVE_JOINT_VCV:
            // unreachable in practice (Gibbs move, always accepted) but kept
            // correct in case a NaN likelihood ever turns the ratio around
            for(TipModelV2* t : updatableTips)
                t->revertVarianceDraw();
            break;
        case MOVE_JOINT_MEAN:
            // likewise unreachable for a Gibbs move, but the tip means feed
            // the contrasts, so the evolutionary layer has to be rolled back
            // with them
            for(int k = 0; k < (int)updatableTips.size(); k++){
                updatableTips[k]->revertMeanDraw();
                MultivariateBrownianMotionV2::tipData.row(updatableTipNodeIdxs[k]) = updatableTips[k]->getTipMean();
            }
            MultivariateBrownianMotionV2::instantiateIndependentContrasts();
            evoLnLCached = evoLnLAccepted;
            evoLnLDirty  = false;
            break;
        case MOVE_TIP:
            updatedTipModel->updateForRejection();
            if(tipMeanMoved == true){
                MultivariateBrownianMotionV2::tipData.row(savedTipIdx) = savedTipDataRow;
                MultivariateBrownianMotionV2::instantiateIndependentContrasts();
                evoLnLCached = evoLnLAccepted;   // state restored -> old value is valid again
                evoLnLDirty  = false;
            }
            break;
        case MOVE_EVO_VCV:
            varianceCovarianceMatrix = evoVcvSaved;
            evoChol      = evoCholSaved;
            evoLogDet    = evoLogDetSaved;
            evoLnLCached = evoLnLAccepted;
            evoLnPCached = evoLnPAccepted;
            evoLnLDirty  = false;
            evoLnPDirty  = false;
            break;
    }
}
