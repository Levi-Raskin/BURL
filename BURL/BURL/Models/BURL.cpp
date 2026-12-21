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
#include "TipModelInterface.hpp"
#include "TipModelV2.hpp"
#include "Tree.hpp"
#include "UserSettings.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

BURL::BURL(Tree* backbone, const std::vector<std::string>& datRN, Eigen::MatrixXd* dat) : MultivariateBrownianMotionV2(),
    updatedTipModel(nullptr),
    sweepRemaining(0),
    lastMove(MOVE_EVO_VCV),
    jointVcvProbability(0.25),
    jointMeanProbability(0.25),
    tipMoveProbability(0.25),
    evoLogDetSaved(0.0),
    omegaSaved(1.0),
    evoLnLCached(0.0),
    evoLnLAccepted(0.0),
    evoLnPCached(0.0),
    evoLnPAccepted(0.0),
    evoLnLDirty(true),
    evoLnPDirty(true),
    evoVcvInverseValid(false),
    tipMeanMoved(false),
    updateTipsOn(true),
    savedTipIdx(-1){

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
        for(TipModelInterface* t : updatableTips){
            t->disableVarianceMove();
            if(settings.getMeansUseGibbs() == true)
                t->disableMeanMove();
        }
        if(settings.getMeansUseGibbs() == false){
            tipMoveProbability   += jointMeanProbability;
            jointMeanProbability  = 0.0;
        }
    }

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

    // Buffers for the saved evolutionary state (restored if a move is rejected).
    evoCholSaved.resize(numberOfTraits, numberOfTraits);
    evoVcvSaved.resize(numberOfTraits, numberOfTraits);

    // Buffers for the mean full conditional.
    evoVcvInverse.resize(numberOfTraits, numberOfTraits);
    meanPrecision.resize(numberOfTraits, numberOfTraits);
    meanDataPrecision.resize(numberOfTraits, numberOfTraits);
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
    for(TipModelInterface* t : tipModels)
        delete t;
}

std::vector<std::string> BURL::getParameterNames(void){
    std::vector<std::string> parmNames = MultivariateBrownianMotionV2::getParameterNames();
    for(TipModelInterface* t : tipModels){
        std::vector<std::string> n = t->getParameterNames();
        parmNames.insert(parmNames.end(), n.begin(), n.end());
    }
    return parmNames;
}

std::vector<double> BURL::getParameterString(void){
    parmValues = MultivariateBrownianMotionV2::getParameterString();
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

    double lnp = evoLnPCached;
    for(TipModelInterface* t : tipModels)
        lnp += t->lnPriorProbability();
    return lnp;
}

#pragma mark - Proposal mechanisms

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

    lastMove = MOVE_EVO_VCV;
    drawEvolutionaryVcv();
    evoLnLDirty = true;
    evoLnPDirty = true;
    return std::numeric_limits<double>::max();
}

void BURL::updateForAcceptance(void){
    switch(lastMove){
        case MOVE_JOINT_VCV:
            for(TipModelInterface* t : updatableTips)
                t->commitVarianceDraw();
            break;
        case MOVE_JOINT_MEAN:
            for(TipModelInterface* t : updatableTips)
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
            for(TipModelInterface* t : updatableTips)
                t->revertVarianceDraw();
            break;
        case MOVE_JOINT_MEAN:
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
            setOmega(omegaSaved);
            evoVcvInverseValid = false;
            evoLnLCached = evoLnLAccepted;
            evoLnPCached = evoLnPAccepted;
            evoLnLDirty  = false;
            evoLnPDirty  = false;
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

    // one Gibbs scan: Sigma | omega, contrasts (also refreshes evoChol and evoLogDet), then omega | Sigma
    updateVarianceCovarianceMatrix();
    updateOmega(evoChol);
    evoVcvInverseValid = false;
}

// ------- intraspecific VCVs ------- //

double BURL::jointVarianceSweep(void){
    RandomVariable& rng = RandomVariable::randomVariableInstance();

    for(TipModelInterface* t : updatableTips)
        t->drawVarianceBartlett(&rng);
    for(TipModelInterface* t : updatableTips)
        t->completeVarianceDraw();
        
    return std::numeric_limits<double>::max();
}

// ------- intraspecific means ------- //

double BURL::jointMeanSweep(void){
    RandomVariable& rng = RandomVariable::randomVariableInstance();

    if(evoVcvInverseValid == false){
        evoVcvInverse.setIdentity();
        evoChol.triangularView<Eigen::Lower>().solveInPlace(evoVcvInverse);
        evoChol.transpose().triangularView<Eigen::Upper>().solveInPlace(evoVcvInverse);
        evoVcvInverseValid = true;
    }

    for(int k = 0; k < (int)updatableTips.size(); k++){
        TipModelInterface* tip = updatableTips[k];
        const int    nodeIdx = updatableTipNodeIdxs[k];
        const double nObs    = (double)tip->getNumObservations();

        // ---- data half: n Sigma^-1 and n Sigma^-1 ybar -------------------
        meanDataPrecision = nObs * tip->getVarianceInverse();

        meanPrecision     = meanDataPrecision;
        meanRhs.noalias() = meanDataPrecision * tip->getDataMean();

        // ---- Brownian motion half ----------------------------------------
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

    MultivariateBrownianMotionV2::instantiateIndependentContrasts();
    evoLnLDirty = true;

    return std::numeric_limits<double>::max();
}
