#include "BURLPocketShared.hpp"
#include "Msg.hpp"
#include "IntraspecificHyperParameter.hpp"
#include "Parameters/ParameterIntraspecificVarianceGibbs.hpp"
#include "Probability.hpp"
#include "TipModelInterface.hpp"
#include "Utility.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

BURLPocketShared::BURLPocketShared(Tree* backbone, const std::vector<std::string>& datRN, Eigen::MatrixXd* dat) : BURLSharedVCV(backbone, datRN, dat),
    pinned(false),
    hasTarget(false),
    hyperConditioned(false),
    targetHyper(false),
    targetHyperShape(1.0){
}

void BURLPocketShared::accummulateConditionalProbability(void){
    double lnprob = 0.0;
    
    if (targetHyper == true){
        BURLSharedVCV::collectOmegaStatistics();
        lnprob = BURL::omegaHyper->lnConditionalOrdinate(targetHyperPsi, targetHyperShape, omegaScratch, precisionScratch);
    }else if (hasTarget == false){
        BURL::MultivariateBrownianMotionV2::instantiateIndependentContrasts();
        BURL::MultivariateBrownianMotionV2::refreshIWPosterior();
        lnprob = Probability::InverseWishart::lnPdf(evoVCV, BURL::MultivariateBrownianMotionV2::psiN, BURL::MultivariateBrownianMotionV2::dof + BURL::MultivariateBrownianMotionV2::numContrasts);
    }else{
        BURLSharedVCV::refreshResiduals();
        sharedVariance->markDataDirty();
        sharedVariance->refreshIWPosterior();
        lnprob = Probability::InverseWishart::lnPdf(targetVCV, sharedVariance->getPsiN(), sharedVariance->getDofN());
    }
    
    lnConditionals.push_back(lnprob);
}

double BURLPocketShared::getConditionalProbability(double burnIn){
    if(!(burnIn >= 0.0 && burnIn < 1.0))
        Msg::error("burn-in fraction must be in [0, 1)");
    if(lnConditionals.empty())
        Msg::error("no conditional densities have been accumulated");
    const size_t first = (size_t)(burnIn * (double)lnConditionals.size());
    return Utility::Math::logSumExp(lnConditionals, first) - std::log((double)(lnConditionals.size() - first));
}

double BURLPocketShared::getConditionalProbabilityStdErr(double burnIn){
    return Utility::Math::logMeanExpStdErr(lnConditionals, (size_t)(burnIn * (double)lnConditionals.size()));
}

double BURLPocketShared::lnIntegratedLikelihood(void){
    return BURL::lnLikelihoodIntegratedOverMeans();
}

double BURLPocketShared::lnPriorAtPins(void){
    return BURLSharedVCV::lnPriorProbability();
}

void BURLPocketShared::cycle(void){
    update();
    updateForAcceptance();
}

void BURLPocketShared::reset(void){
    lnConditionals.clear();
    pinned = false;
    hasTarget = false;
    hyperConditioned = false;
    targetHyper = false;
    targetVCV.resize(0, 0);
}

void BURLPocketShared::setEvolVCV(const Eigen::MatrixXd& m){
    if(m.rows() != BURL::numberOfTraits || m.cols() != BURL::numberOfTraits)
        Msg::error("evolutionary VCV has the wrong dimensions");
    evoVCV = m;
    BURL::varianceCovarianceMatrix = m;
    BURL::refreshEvoFactorization();
    BURL::evoVcvSaved    = m;
    BURL::evoCholSaved   = BURL::evoChol;
    BURL::evoLogDetSaved = BURL::evoLogDet;
    BURL::evoVcvInverseValid = false;
    BURL::evoLnLDirty    = true;
    BURL::evoLnPDirty    = true;
}

double BURLPocketShared::snapOmegaShape(double a){
    return BURL::omegaHyper->nearestShape(a);
}

void BURLPocketShared::setTargetHyper(const Eigen::MatrixXd& psi, double a){
    if(hyperConditioned == true)
        Msg::error("the intraspecific hyper-parameters are already pinned, so they cannot be the target");
    targetHyper      = true;
    targetHyperPsi   = psi;
    targetHyperShape = a;
}

void BURLPocketShared::setOmegaHyper(const Eigen::MatrixXd& psi, double a){
    BURL::omegaHyper->setState(psi, a);
    hyperConditioned = true;
    targetHyper = false;
}

void BURLPocketShared::setTipMean(const std::string& t, const Eigen::VectorXd& mu){
    if(mu.size() != BURL::numberOfTraits)
        Msg::error("mean for " + t + " has the wrong dimensions");
    auto it = std::find(BURL::tipNames.begin(), BURL::tipNames.end(), t);
    if(it == BURL::tipNames.end())
        Msg::error("cannot set the mean of unknown taxon " + t);
    TipModelInterface* tip = BURL::tipModels[it - BURL::tipNames.begin()];
    for(int k = 0; k < (int)BURL::updatableTips.size(); k++){
        if(BURL::updatableTips[k] == tip){
            tip->setMean(mu);
            BURL::MultivariateBrownianMotionV2::tipData.row(BURL::updatableTipNodeIdxs[k]) = mu.transpose();
            return;
        }
    }
    Msg::error(t + " has only one observation, so its mean is fixed at the observation");
}

void BURLPocketShared::setTargetTip(const Eigen::MatrixXd& m, const std::string& t){
    if(m.rows() != BURL::numberOfTraits || m.cols() != BURL::numberOfTraits)
        Msg::error("intraspecific VCV " + t + " has the wrong dimensions");
    if(pinned == true)
        Msg::error("the shared intraspecific VCV is already pinned, so it cannot be the target");
    targetVCV = m;
    hasTarget = true;
}

void BURLPocketShared::setTipVCV(const Eigen::MatrixXd& m, double omega, const std::string& t){
    if(m.rows() != BURL::numberOfTraits || m.cols() != BURL::numberOfTraits)
        Msg::error("intraspecific VCV " + t + " has the wrong dimensions");
    sharedVariance->pinState(m, omega);
    for(TipModelInterface* tip : BURL::updatableTips)
        tip->adoptVariance(*sharedVariance);
    pinned = true;
    hasTarget = false;
    targetVCV.resize(0, 0);
}

double BURLPocketShared::update(void){
    BURL::refreshEvoVcvInverse();
    
    if(pinned == false){
        BURLSharedVCV::drawTipBlock();
        if(hyperConditioned == false)
            BURLSharedVCV::updateOmegaHyper();
    }else{
        for(int k = 0; k < (int)BURL::updatableTips.size(); k++)
            BURL::prepareMeanDraw(k);
    }
    BURL::jointMeanSweep();
    
    for(TipModelInterface* t : BURL::withinTipMoveTips){
        t->update();
        t->updateForAcceptance();
    }

    accummulateConditionalProbability();
    
    return std::numeric_limits<double>::max();
}
