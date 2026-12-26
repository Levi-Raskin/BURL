#include "BURLPocket.hpp"
#include "Msg.hpp"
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
    evoVCVConditioned(true){
    tipVCVConditioned.assign(BURL::updatableTips.size(), false);
}

void BURLPocket::accummulateConditionalProbability(void){
    double lnprob = 0.0;
    
    //which are we accumulating
    if (std::find(tipVCVConditioned.begin(), tipVCVConditioned.end(), true) == tipVCVConditioned.end()){
        //all tip VCVs are free; must be conditioning ONLY on evo VCV matrix
        BURL::MultivariateBrownianMotionV2::refreshIWPosterior();
        lnprob = Probability::InverseWishart::lnPdf(evoVCV, BURL::MultivariateBrownianMotionV2::psiN, BURL::MultivariateBrownianMotionV2::dof + BURL::MultivariateBrownianMotionV2::numContrasts);
    }else{
        for(int k = 0; k < (int)BURL::updatableTips.size(); k++){
            if(tipVCVConditioned[k] == true){
                ParameterIntraspecificVarianceGibbs* p = static_cast<TipModelV2*>(BURL::updatableTips[k])->getTaxonVariance();
                p->refreshIWPosterior();
                lnprob = Probability::InverseWishart::lnPdf(p->getValue(), p->getPsiN(), p->getDofN());
            }
        }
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

void BURLPocket::reset(void){
    lnConditionals.clear();
    std::fill(tipVCVConditioned.begin(), tipVCVConditioned.end(), false);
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
        
    BURL::jointMeanSweep();
    
    //update missing data (only tips that have some); Gibbs draws are always accepted, so commit them as Mcmc would
    for(TipModelInterface* t : BURL::withinTipMoveTips){
        t->update();
        t->updateForAcceptance();
    }

    accummulateConditionalProbability();
    
    return std::numeric_limits<double>::max();
}
