#include "BURLPocket.hpp"
#include "Msg.hpp"
#include "IntraspecificHyperParameter.hpp"
#include "Parameters/ParameterIntraspecificVarianceGibbs.hpp"
#include "Probability.hpp"
#include "RandomVariable.hpp"
#include "TipModelInterface.hpp"
#include "TipModelV2.hpp"
#include "UserSettings.hpp"
#include "Utility.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

BURLPocket::BURLPocket(Tree* backbone, const std::vector<std::string>& datRN, Eigen::MatrixXd* dat) : BURL(backbone, datRN, dat),
    evoVCVConditioned(true),
    hyperConditioned(false),
    targetHyper(false),
    targetHyperShape(1.0),
    targetTip(-1){
    tipVCVConditioned.assign(BURL::updatableTips.size(), false);
}

void BURLPocket::accummulateConditionalProbability(void){
    double lnprob = 0.0;
    
    //which are we accumulating
    if (targetHyper == true){
        BURL::collectOmegaStatistics();
        lnprob = BURL::omegaHyper->lnConditionalOrdinate(targetHyperPsi, targetHyperShape, omegaScratch, precisionScratch);
    }else if (targetTip < 0){
        //no target tip: the ordinate is the evo VCV, so the tip means are the only things it depends on
        BURL::MultivariateBrownianMotionV2::instantiateIndependentContrasts();   // contrasts of the current tip means
        BURL::MultivariateBrownianMotionV2::refreshIWPosterior();
        lnprob = Probability::InverseWishart::lnPdf(evoVCV, BURL::MultivariateBrownianMotionV2::psiN, BURL::MultivariateBrownianMotionV2::dof + BURL::MultivariateBrownianMotionV2::numContrasts);
    }else{
        //the target tip is free (sampled); its VCV conditional is evaluated at the ordinate point, given the
        //current mean, data and omega. Pinned tips contribute nothing here: they were the earlier ordinates.
        ParameterIntraspecificVarianceGibbs* p = static_cast<TipModelV2*>(BURL::updatableTips[targetTip])->getTaxonVariance();
        p->refreshIWPosterior();
        lnprob = Probability::InverseWishart::lnPdf(targetVCV, p->getPsiN(), p->getDofN());
    }
    
    lnConditionals.push_back(lnprob);
}

double BURLPocket::getConditionalProbability(double burnIn){
    if(!(burnIn >= 0.0 && burnIn < 1.0))
        Msg::error("burn-in fraction must be in [0, 1)");
    if(lnConditionals.empty())
        Msg::error("no conditional densities have been accumulated");
    const size_t first = (size_t)(burnIn * (double)lnConditionals.size());
    return Utility::Math::logSumExp(lnConditionals, first) - std::log((double)(lnConditionals.size() - first));
}

double BURLPocket::getConditionalProbabilityStdErr(double burnIn){
    return Utility::Math::logMeanExpStdErr(lnConditionals, (size_t)(burnIn * (double)lnConditionals.size()));
}

double BURLPocket::lnIntegratedLikelihood(void){
    return BURL::lnLikelihoodIntegratedOverMeans();
}

double BURLPocket::lnPriorAtPins(void){
    return BURL::lnPriorProbability();
}

void BURLPocket::cycle(void){
    update();
    updateForAcceptance();
}

void BURLPocket::reset(void){
    lnConditionals.clear();
    std::fill(tipVCVConditioned.begin(), tipVCVConditioned.end(), false);
    hyperConditioned = false;
    targetHyper = false;
    targetTip = -1;
    targetVCV.resize(0, 0);
}

void BURLPocket::setEvolVCV(const Eigen::MatrixXd& m){
    if(m.rows() != BURL::numberOfTraits || m.cols() != BURL::numberOfTraits)
        Msg::error("evolutionary VCV has the wrong dimensions");
    evoVCV = m;
    BURL::varianceCovarianceMatrix = m;
    BURL::refreshEvoFactorization();                // evoChol and evoLogDet from varianceCovarianceMatrix
    BURL::evoVcvSaved    = m;
    BURL::evoCholSaved   = BURL::evoChol;
    BURL::evoLogDetSaved = BURL::evoLogDet;
    BURL::evoVcvInverseValid = false;               // update() rebuilds Sigma_evo^-1 before the mean draws
    BURL::evoLnLDirty    = true;
    BURL::evoLnPDirty    = true;
    evoVCVConditioned    = true;
}

double BURLPocket::snapOmegaShape(double a){
    return BURL::omegaHyper->nearestShape(a);
}

void BURLPocket::setTargetHyper(const Eigen::MatrixXd& psi, double a){
    if(hyperConditioned == true)
        Msg::error("the intraspecific hyper-parameters are already pinned, so they cannot be the target");
    targetHyper      = true;
    targetHyperPsi   = psi;
    targetHyperShape = a;
}

void BURLPocket::setOmegaHyper(const Eigen::MatrixXd& psi, double a){
    BURL::omegaHyper->setState(psi, a);
    hyperConditioned = true;
    targetHyper = false;
}

void BURLPocket::setTipMean(const std::string& t, const Eigen::VectorXd& mu){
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

void BURLPocket::setTargetTip(const Eigen::MatrixXd& m, const std::string& t){
    if(m.rows() != BURL::numberOfTraits || m.cols() != BURL::numberOfTraits)
        Msg::error("intraspecific VCV for " + t + " has the wrong dimensions");
    auto it = std::find(BURL::tipNames.begin(), BURL::tipNames.end(), t);
    if(it == BURL::tipNames.end())
        Msg::error("cannot target the VCV of unknown taxon " + t);
    TipModelInterface* tip = BURL::tipModels[it - BURL::tipNames.begin()];
    for(int k = 0; k < (int)BURL::updatableTips.size(); k++){
        if(BURL::updatableTips[k] == tip){
            if(tipVCVConditioned[k])
                Msg::error(t + " is already pinned, so it cannot be the target");
            targetTip = k;
            targetVCV = m;
            return;
        }
    }
    Msg::error(t + " has only one observation, so it has no intraspecific VCV to target");
}

void BURLPocket::setTipVCV(const Eigen::MatrixXd& m, double omega, const std::string& t){
    if(m.rows() != BURL::numberOfTraits || m.cols() != BURL::numberOfTraits)
        Msg::error("intraspecific VCV for " + t + " has the wrong dimensions");
    auto it = std::find(BURL::tipNames.begin(), BURL::tipNames.end(), t);
    if(it == BURL::tipNames.end())
        Msg::error("cannot condition on a VCV for unknown taxon " + t);
    TipModelInterface* tip = BURL::tipModels[it - BURL::tipNames.begin()];
    for(int k = 0; k < (int)BURL::updatableTips.size(); k++){
        if(BURL::updatableTips[k] == tip){
            static_cast<TipModelV2*>(tip)->setVariance(m, omega);
            tipVCVConditioned[k] = true;
            if(targetTip == k){
                targetTip = -1;
                targetVCV.resize(0, 0);
            }
            return;
        }
    }
    Msg::error(t + " has only one observation, so it has no intraspecific VCV to condition on");
}

double BURLPocket::update(void){
    RandomVariable& rng = RandomVariable::randomVariableInstance();
    
    BURL::refreshEvoVcvInverse();
    
    //update tip VCV matrices and omegas (free tips only); the mean draws are prepared for every tip because
    //they depend on the data mean (which imputation changes) as well as on the tip's VCV
    for(int k = 0; k < (int)BURL::updatableTips.size(); k++){
        if(tipVCVConditioned[k] == false){
            BURL::updatableTips[k]->drawVarianceBartlett(&rng);
            BURL::updatableTips[k]->completeVarianceDraw();
            BURL::updatableTips[k]->drawOmega();
        }
        BURL::prepareMeanDraw(k);
    }
    if(hyperConditioned == false)
        BURL::updateOmegaHyper();
        
    BURL::jointMeanSweep();
    
    //update missing data (only tips that have some); Gibbs draws are always accepted, so commit them as Mcmc would
    for(TipModelInterface* t : BURL::withinTipMoveTips){
        t->update();
        t->updateForAcceptance();
    }

    accummulateConditionalProbability();
    
    return std::numeric_limits<double>::max();
}
