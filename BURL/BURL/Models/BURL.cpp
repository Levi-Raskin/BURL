#include "Msg.hpp"
#include "MultivariateBrownianMotionV2.hpp"
#include "Node.hpp"
#include "IntraspecificHyperParameter.hpp"
#include "Parameter.hpp"
#include "ParameterIntraspecificMean.hpp"
#include "ParameterTree.hpp"
#include "BURL.hpp"
#include "Probability.hpp"
#include "RandomVariable.hpp"
#include "ThreadPool.hpp"
#include "TipModelInterface.hpp"
#include "TipModelV2.hpp"
#include "Tree.hpp"
#include "UserSettings.hpp"

#include <cmath>
#include <algorithm>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
    double pooledWithinVariance(const std::map<std::string, Eigen::MatrixXd>& tipMatrices){
        double ss  = 0.0;
        double dof = 0.0;
        for(const auto& s : tipMatrices){
            const Eigen::MatrixXd& y = s.second;
            for(int c = 0; c < y.cols(); c++){
                int    n   = 0;
                double sum = 0.0;
                for(int r = 0; r < y.rows(); r++)
                    if(std::isnan(y(r, c)) == false){
                        n++;
                        sum += y(r, c);
                    }
                if(n < 2)
                    continue;
                const double mu = sum / (double)n;
                for(int r = 0; r < y.rows(); r++)
                    if(std::isnan(y(r, c)) == false)
                        ss += (y(r, c) - mu) * (y(r, c) - mu);
                dof += (double)(n - 1);
            }
        }
        return (dof > 0.0 && ss > 0.0) ? ss / dof : 1.0;
    }
}

BURL::BURL(Tree* backbone, const std::vector<std::string>& datRN, Eigen::MatrixXd* dat) : MultivariateBrownianMotionV2(),
    updatedTipModel(nullptr),
    pool(nullptr),
    omegaHyper(nullptr),
    sweepRemaining(0),
    numThreads(1),
    lastMove(MOVE_SWEEP),
    tipMoveProbability(0.75), // probability of updating missing data
    evoLogDetSaved(0.0),
    omegaSaved(1.0),
    evoLnLCached(0.0),
    evoLnLAccepted(0.0),
    evoLnPCached(0.0),
    evoLnPAccepted(0.0),
    evoLnLDirty(true),
    evoLnPDirty(true),
    evoVcvInverseValid(false),
    updateTipsOn(true){

    UserSettings& settings = UserSettings::userSettings();

    // working copy of the tree; tips without data are dropped from it
    Tree fixedTree(*backbone);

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

    fixedTree.initializeDownPassSequence();
    fixedTree.forceBinary();
    fixedTree.reindexNodes();
    fixedTree.initializeDownPassSequence();

    if(fixedTree.getNumTaxa() < 3)
        Msg::error("BURL needs at least 3 taxa that are in both the tree and the data; found " + std::to_string(fixedTree.getNumTaxa()));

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
    // group the rows of the data by taxon, then build each taxon's matrix at its final size
    std::map<std::string, std::vector<int>> rowsByTaxon;
    for(int i = 0; i < (int)datRN.size(); i++)
        rowsByTaxon[datRN[i]].push_back(i);

    const bool logTransform = settings.getLogTransformData();
    std::map<std::string, Eigen::MatrixXd> tipMatrices;
    for(const auto& [taxName, rows] : rowsByTaxon){
        Eigen::MatrixXd tipDat((int)rows.size(), (int)dat->cols());
        for(int r = 0; r < (int)rows.size(); r++)
            tipDat.row(r) = dat->row(rows[r]);

        if(logTransform == true){
            for(int r = 0; r < tipDat.rows(); r++)
                for(int c = 0; c < tipDat.cols(); c++)
                    if(std::isnan(tipDat(r, c)) == false && tipDat(r, c) <= 0.0)
                        Msg::error("Log-transform requested, but " + taxName + " has a non-positive value (" + std::to_string(tipDat(r, c)) + ") in trait " + std::to_string(c));
            tipDat = tipDat.array().log();
        }
        tipMatrices.emplace(taxName, std::move(tipDat));
    }

    omegaHyper = new IntraspecificHyperParameter((int)dat->cols(), (settings.getCoverageCheck() == true) ? IntraspecificHyperParameter::defaultPriorScale : pooledWithinVariance(tipMatrices));

    tipNames.reserve(tipMatrices.size());
    tipModels.reserve(tipMatrices.size());

    for(auto& s : tipMatrices){
        tipNames.push_back(s.first);

        TipModelInterface* newTipModel = nullptr;
        if(1 == 1) // will add future tip models here
            newTipModel = new TipModelV2(s.first, s.second, this);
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
    MultivariateBrownianMotionV2::addData(tipNames, &tipMeansConcat, fixedTree);

    if((int)tipModels.size() != fixedTree.getNumTaxa())
        Msg::error("diff # of tip models instantiated from taxa");

    for(int idx = 0; idx < (int)tipModels.size(); idx++){
        if(tipModels[idx]->hasIntraspecificParameters() == true){
            updatableTips.push_back(tipModels[idx]);
            updatableTipNodeIdxs.push_back(tipNodeIdxs[idx]);
        }
    }

    if(updatableTips.empty() == true){
        updateTipsOn = false;
    }else{
        // Worker threads for the tip-VCV block of the sweep (-nt). They only pay off for large data sets and
        // would compete with the chains for cores under MC3, so the default is serial.
        numThreads = (settings.getNumChains() == 1) ? settings.getNumThreads() : 1;
        if(numThreads > 1 && updatableTips.size() > 1)
            pool = new ThreadPool(numThreads - 1);
    }

    for(int idx = 0; idx < (int)tipModels.size(); idx++){
        if(tipModels[idx]->hasWithinTipMoves() == true){
            withinTipMoveTips.push_back(tipModels[idx]);
        }
    }
    
    if(withinTipMoveTips.empty() == true)
        tipMoveProbability = 0.0;       // nothing to impute: every cycle is a full sweep

    // Buffers for the saved evolutionary state (restored if a move is rejected).
    evoCholSaved.resize(numberOfTraits, numberOfTraits);
    evoVcvSaved.resize(numberOfTraits, numberOfTraits);

    // Buffers for the mean full conditional.
    evoVcvInverse.resize(numberOfTraits, numberOfTraits);
    meanPrecisionLlt.resize(updatableTips.size());
    meanDataRhs.assign(updatableTips.size(), Eigen::VectorXd::Zero(numberOfTraits));
    meanRhs.resize(numberOfTraits);
    meanDraw.resize(numberOfTraits);
    meanNoise.resize(numberOfTraits);
    phyloNeighborSum.resize(numberOfTraits);

    updatedParameter = nullptr;

    buildPhylogeneticPrecision();

    evoLnLCached   = MultivariateBrownianMotionV2::lnLikelihood();
    evoLnLAccepted = evoLnLCached;
    evoLnPCached   = MultivariateBrownianMotionV2::lnPriorProbability();
    evoLnPAccepted = evoLnPCached;
    evoLnLDirty    = false;
    evoLnPDirty    = false;
    evoVcvSaved    = varianceCovarianceMatrix;
    evoCholSaved   = evoChol;
    evoLogDetSaved = evoLogDet;
    omegaSaved     = omega;
}

BURL::~BURL(void){
    delete pool;
    delete omegaHyper;
    for(TipModelInterface* t : tipModels)
        delete t;
}

std::vector<std::string> BURL::getParameterNames(void){
    std::vector<std::string> parmNames = MultivariateBrownianMotionV2::getParameterNames();
    omegaHyper->appendNames(parmNames);
    for(TipModelInterface* t : tipModels){
        std::vector<std::string> n = t->getParameterNames();
        parmNames.insert(parmNames.end(), n.begin(), n.end());
    }
    return parmNames;
}

std::vector<double> BURL::getParameterString(void){
    parmValues = MultivariateBrownianMotionV2::getParameterString();
    omegaHyper->appendValues(parmValues);
    for(TipModelInterface* t : tipModels){
        scratchVec = t->getParameterString();
        parmValues.insert(parmValues.end(), scratchVec.begin(), scratchVec.end());
    }
    return parmValues;
}

void BURL::print(void){
    for(TipModelInterface* t : tipModels)
        t->print();
    std::cout << "\n";
}


#pragma mark - Probability calculations

// ------- log likelihood ------- //
double BURL::lnLikelihood(void){
    if(evoLnLDirty == true){
        evoLnLCached = MultivariateBrownianMotionV2::lnLikelihood();
        evoLnLDirty  = false;
    }

    double lnl = evoLnLCached;
    for(TipModelInterface* t : tipModels)
        lnl += t->lnLikelihood();
    return lnl;
}

// ------- log prior ------- //

double BURL::lnPriorProbability(void){
    if(evoLnPDirty == true){
        evoLnPCached = MultivariateBrownianMotionV2::lnPriorProbability();
        evoLnPDirty  = false;
    }

    double lnp = evoLnPCached + omegaHyper->lnPriorOfHyper();
    for(TipModelInterface* t : tipModels)
        lnp += t->lnPriorProbability();
    for(TipModelInterface* t : updatableTips)
        lnp += omegaHyper->lnPriorOfOmega(t->getOmega());
    return lnp;
}

double BURL::lnLikelihoodIntegratedOverMeans(void){
    refreshEvoVcvInverse();
    const int p = numberOfTraits;
    const int m = (int)updatableTips.size();
    if(m == 0)
        return lnLikelihood();

    std::vector<bool> isUpdatable(numberOfTips, false);
    for(int idx : updatableTipNodeIdxs)
        isUpdatable[idx] = true;

    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(m * p, m * p);
    Eigen::VectorXd rhs(m * p);
    std::vector<Eigen::MatrixXd> info(m);
    std::vector<Eigen::VectorXd> infoRhs(m);
    double lnConst = 0.0;
    for(int a = 0; a < m; a++){
        double c;
        static_cast<TipModelV2*>(updatableTips[a])->getObservedInformation(info[a], infoRhs[a], c);
        lnConst += c;
        const int nodeA = updatableTipNodeIdxs[a];
        phyloNeighborSum.setZero();
        for(int j = 0; j < numberOfTips; j++)
            if(isUpdatable[j] == false)
                phyloNeighborSum.noalias() += phyloPrecision(nodeA, j) * MultivariateBrownianMotionV2::tipData.row(j).transpose();
        rhs.segment(a * p, p) = infoRhs[a] - evoVcvInverse * phyloNeighborSum;
        for(int b = 0; b < m; b++)
            H.block(a * p, b * p, p, p) = phyloPrecision(nodeA, updatableTipNodeIdxs[b]) * evoVcvInverse;
        H.block(a * p, a * p, p, p) += info[a];
    }

    Eigen::LLT<Eigen::MatrixXd> llt(H);
    if(llt.info() != Eigen::Success)
        Msg::error("the precision of the tip means is not positive definite");
    const Eigen::VectorXd mode = llt.solve(rhs);
    const double lnDetH = 2.0 * llt.matrixLLT().diagonal().array().log().sum();

    for(int a = 0; a < m; a++){
        updatableTips[a]->setMean(mode.segment(a * p, p));
        MultivariateBrownianMotionV2::tipData.row(updatableTipNodeIdxs[a]) = mode.segment(a * p, p).transpose();
    }
    MultivariateBrownianMotionV2::instantiateIndependentContrasts();
    evoLnLDirty = true;

    double lnl = MultivariateBrownianMotionV2::lnLikelihood() + lnConst;
    for(int a = 0; a < m; a++){
        const Eigen::VectorXd mu = mode.segment(a * p, p);
        lnl += infoRhs[a].dot(mu) - 0.5 * mu.dot(info[a] * mu);
    }

    return lnl + 0.5 * (double)(m * p) * MultivariateBrownianMotionV2::log2Pi - 0.5 * lnDetH;
}

#pragma mark - Proposal mechanisms

double BURL::update(void){
    RandomVariable& rng = RandomVariable::randomVariableInstance();

    if(updateTipsOn == true && withinTipMoveTips.empty() == false && rng.uniformRv() < tipMoveProbability){
        lastMove = MOVE_TIP;

        int drawIdx = (int)(rng.uniformRv() * withinTipMoveTips.size());
        if(drawIdx >= (int)withinTipMoveTips.size())
            drawIdx = (int)withinTipMoveTips.size() - 1;

        updatedTipModel = withinTipMoveTips[drawIdx];     // imputes the missing values of one tip
        return updatedTipModel->update();
    }

    lastMove = MOVE_SWEEP;
    return sweep();
}

// One systematic scan. Block A draws the evolutionary VCV and then, for every tip, its VCV, its omega and the
// factorization of its mean full conditional. Those per-tip steps depend only on that tip's own state and on the
// evolutionary VCV, so the tips run concurrently. Block B then draws the means one tip at a time (Gauss-Seidel:
// each mean conditions on its relatives' current means) and finally the evolutionary omega.
double BURL::sweep(void){
    drawEvolutionaryVcv();
    if(updateTipsOn == true){
        refreshEvoVcvInverse();
        drawTipBlock();
        updateOmegaHyper();
        jointMeanSweep();
    }
    updateOmega(evoChol);
    evoLnLDirty = true;
    evoLnPDirty = true;
    return std::numeric_limits<double>::max();
}

void BURL::updateForAcceptance(void){
    switch(lastMove){
        case MOVE_SWEEP:
            for(TipModelInterface* t : updatableTips){
                t->commitVarianceDraw();
                t->commitMeanDraw();
            }
            evoLnLAccepted = evoLnLCached;
            evoLnPAccepted = evoLnPCached;
            break;
        case MOVE_TIP:
            updatedTipModel->updateForAcceptance();
            break;
    }
}

void BURL::updateForRejection(void){
    switch(lastMove){
        case MOVE_SWEEP:
            for(int k = 0; k < (int)updatableTips.size(); k++){
                updatableTips[k]->revertVarianceDraw();
                updatableTips[k]->revertMeanDraw();
                MultivariateBrownianMotionV2::tipData.row(updatableTipNodeIdxs[k]) = updatableTips[k]->getTipMean();
            }
            varianceCovarianceMatrix = evoVcvSaved;
            evoChol      = evoCholSaved;
            evoLogDet    = evoLogDetSaved;
            setOmega(omegaSaved);
            evoVcvInverseValid = false;
            MultivariateBrownianMotionV2::instantiateIndependentContrasts();
            evoLnLCached = evoLnLAccepted;
            evoLnPCached = evoLnPAccepted;
            evoLnLDirty  = false;
            evoLnPDirty  = false;
            break;
        case MOVE_TIP:
            updatedTipModel->updateForRejection();
            break;
    }
}

// ------- Phylogeny ------- //

void BURL::buildPhylogeneticPrecision(void){
    const int nTips = numberOfTips;
    if(nTips < 2)
        Msg::error("need at least two taxa to condition a tip mean on its relatives");

    int maxNodeIndex = 0;
    for(Node* n : dpseq)
        maxNodeIndex = std::max(maxNodeIndex, n->getIndex());
    std::vector<std::vector<int>> descendantTips(maxNodeIndex + 1);

    Eigen::MatrixXd phyloVcv = Eigen::MatrixXd::Zero(nTips, nTips);

    for(Node* n : dpseq){
        const int nIdx = n->getIndex();
        if(n->getIsTip() == true){
            if(nIdx >= nTips)
                Msg::error("tip node index " + std::to_string(nIdx) + " out of range; tips must be indexed before internal nodes");
            descendantTips[nIdx].push_back(nIdx);
        }else{
            for(Node* d : n->getDescendants()){
                const std::vector<int>& below = descendantTips[d->getIndex()];
                descendantTips[nIdx].insert(descendantTips[nIdx].end(), below.begin(), below.end());
            }
        }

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
            
    if(numContrasts != numberOfTips - 1)
        Msg::error("expected numberOfTips - 1 contrasts; the fixed tree root is not binary");

    Eigen::MatrixXd viaQ = MultivariateBrownianMotionV2::tipData.transpose() * phyloPrecision * MultivariateBrownianMotionV2::tipData;
    Eigen::MatrixXd viaContrasts = contrasts.leftCols(numContrasts) * contrasts.leftCols(numContrasts).transpose();
    const double scale = std::max(1.0, viaQ.cwiseAbs().maxCoeff());
    if((viaQ - viaContrasts).cwiseAbs().maxCoeff() > 1e-8 * scale)
        Msg::error("phylogenetic precision and the independent contrasts disagree");
}

// ------- evolutionary VCV ------- //

void BURL::drawEvolutionaryVcv(void){
    evoVcvSaved    = varianceCovarianceMatrix;
    evoCholSaved   = evoChol;
    evoLogDetSaved = evoLogDet;
    omegaSaved     = omega;

    // Sigma | omega, contrasts (also refreshes evoChol and evoLogDet); omega itself is drawn at the end of sweep()
    updateVarianceCovarianceMatrix();
    evoVcvInverseValid = false;
}

// ------- intraspecific VCVs ------- //

// Per tip: Sigma_k | mean, omega_k; then omega_k | Sigma_k; then the parts of the mean full conditional that do not
// involve the other tips' means. Each iteration touches only tip k (and reads the evolutionary VCV inverse and the
// phylogenetic precision), so iterations can run on different threads.
void BURL::drawTipBlock(void){
    const int n = (int)updatableTips.size();
    auto drawRange = [this](int lo, int hi){
        RandomVariable& rng = RandomVariable::randomVariableInstance();   // thread-local: every thread has its own stream
        for(int k = lo; k < hi; k++){
            updatableTips[k]->drawVarianceBartlett(&rng);
            updatableTips[k]->completeVarianceDraw();
            updatableTips[k]->drawOmega();
            prepareMeanDraw(k);
        }
    };

    if(pool == nullptr){
        drawRange(0, n);
        return;
    }

    // the calling thread takes the first chunk; the pool takes the rest
    const int chunk     = (n + numThreads - 1) / numThreads;
    const int numChunks = (n + chunk - 1) / chunk;
    {
        std::lock_guard<std::mutex> lk(sweepMutex);
        sweepRemaining = numChunks - 1;
    }
    for(int c = 1; c < numChunks; c++){
        const int lo = c * chunk;
        const int hi = std::min(n, lo + chunk);
        pool->enqueue([this, drawRange, lo, hi]{
            drawRange(lo, hi);
            {
                std::lock_guard<std::mutex> lk(sweepMutex);
                sweepRemaining--;
            }
            sweepCv.notify_one();
        });
    }
    drawRange(0, std::min(n, chunk));
    std::unique_lock<std::mutex> lk(sweepMutex);
    sweepCv.wait(lk, [this]{ return sweepRemaining == 0; });
}

void BURL::collectOmegaStatistics(void){
    omegaScratch.clear();
    precisionScratch.setZero(numberOfTraits, numberOfTraits);
    for(TipModelInterface* t : updatableTips){
        omegaScratch.push_back(t->getOmega());
        precisionScratch += t->getOmega() * t->getVarianceInverse();
    }
}

void BURL::updateOmegaHyper(void){
    collectOmegaStatistics();
    omegaHyper->update(&RandomVariable::randomVariableInstance(), omegaScratch, precisionScratch);
}

// ------- intraspecific means ------- //

// Sigma_evo^-1 is needed by prepareMeanDraw (concurrently) and by jointMeanSweep, so it is refreshed before the tip block.
void BURL::refreshEvoVcvInverse(void){
    if(evoVcvInverseValid == true)
        return;
    evoVcvInverse.setIdentity();
    evoChol.triangularView<Eigen::Lower>().solveInPlace(evoVcvInverse);
    evoChol.transpose().triangularView<Eigen::Upper>().solveInPlace(evoVcvInverse);
    evoVcvInverseValid = true;
}

// The part of tip k's mean full conditional that does not involve the other tips' means:
//     precision  Lambda_k = n_k Sigma_k^-1 + q_kk Sigma_evo^-1   (stored as its Cholesky factor)
//     data term  n_k Sigma_k^-1 ybar_k                            (the Brownian-motion term is added in jointMeanSweep)
// It reads only tip k, Sigma_evo^-1 and the phylogenetic precision, so different tips can be prepared concurrently.
void BURL::prepareMeanDraw(int k){
    TipModelInterface*     tip      = updatableTips[k];
    const double           nObs     = (double)tip->getNumObservations();
    const int              nodeIdx  = updatableTipNodeIdxs[k];
    const double           qii      = phyloPrecision(nodeIdx, nodeIdx);
    const Eigen::MatrixXd& sigmaInv = tip->getVarianceInverse();

    meanDataRhs[k].noalias() = nObs * (sigmaInv * tip->getDataMean());

    meanPrecisionLlt[k].compute(nObs * sigmaInv + qii * evoVcvInverse);
    if(meanPrecisionLlt[k].info() != Eigen::Success)
        Msg::error("full conditional precision for an intraspecific mean is not positive definite");
}

// Gauss-Seidel over the tips: each mean is drawn given the current means of its relatives, so this loop is serial.
// All that is left to do per tip is the neighbor sum and two triangular solves; the factorizations were done in
// prepareMeanDraw.
double BURL::jointMeanSweep(void){
    RandomVariable& rng = RandomVariable::randomVariableInstance();

    for(int k = 0; k < (int)updatableTips.size(); k++){
        TipModelInterface* tip = updatableTips[k];
        const int nodeIdx = updatableTipNodeIdxs[k];

        // ---- right-hand side = n Sigma^-1 ybar - Sigma_evo^-1 sum_j Q_kj mu_j ---------------------------------
        phyloNeighborSum.setZero();
        for(int j = 0; j < numberOfTips; j++){
            if(j == nodeIdx)
                continue;
            const double qij = phyloPrecision(nodeIdx, j);
            if(qij != 0.0)
                phyloNeighborSum.noalias() += qij * MultivariateBrownianMotionV2::tipData.row(j).transpose();
        }

        meanRhs = meanDataRhs[k];
        meanRhs.noalias() -= evoVcvInverse * phyloNeighborSum;

        // ---- draw ---------------------------------------------------------
        // With Lambda = L L', mu = L^-T (L^-1 b + z) has mean Lambda^-1 b and
        // covariance L^-T L^-1 = Lambda^-1. One forward solve, one back solve,
        // and never an explicit Lambda^-1.
        meanDraw = meanRhs;
        meanPrecisionLlt[k].matrixL().solveInPlace(meanDraw);
        for(int i = 0; i < numberOfTraits; i++)
            meanNoise(i) = Probability::Normal::rv(&rng);
        meanDraw += meanNoise;
        meanPrecisionLlt[k].matrixU().solveInPlace(meanDraw);

        tip->setMean(meanDraw);
        MultivariateBrownianMotionV2::tipData.row(nodeIdx) = meanDraw;
    }

    MultivariateBrownianMotionV2::instantiateIndependentContrasts();
    evoLnLDirty = true;

    return std::numeric_limits<double>::max();
}
