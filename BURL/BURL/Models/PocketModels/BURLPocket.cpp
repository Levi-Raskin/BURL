#include "BURLPocket.hpp"
#include "Probability.hpp"
#include "RandomVariable.hpp"
#include "TipModelInterface.hpp"
#include "TipModelV2.hpp"
#include "UserSettings.hpp"

#include <vector>

BURLPocket::BURLPocket(Tree* backbone, const std::vector<std::string>& datRN, Eigen::MatrixXd* dat) : BURL(backbone, datRN, dat),
    evoVCVConditioned(true),
    numMonteCarlo(0),
    conditionalProbability(std::numeric_limits<double>::min()){
    for(TipModelInterface* t : tipModels){
        tipVCVConditioned.push_back(false);
    }
}

void BURLPocket::accummulateConditionalProbability(void){
    numMonteCarlo++;
    
    double lnprob = 0.0;
    
    //which are we accumulating
    
    if(conditionalProbability == std::numeric_limits<double>::min()){
        conditionalProbability = lnprob;
    }else{
        conditionalProbability += lnprob;
    }
}

void BURLPocket::reset(void){
    conditionalProbability = std::numeric_limits<double>::min();
    numMonteCarlo = 0;
    for(int i = 0; i < BURL::numberOfTips; i++)
        tipVCVConditioned[i] = false;
}

void BURLPocket::setTipVCV(Eigen::MatrixXd& m, std::string& t){
    int idx = (int)(std::find(BURL::tipNames.begin(), BURL::tipNames.end(), t) - BURL::tipNames.begin());
    tipVCVConditioned[idx] = true;
    static_cast<TipModelV2*>(BURL::tipModels[idx])->setVariance(m);
}

double BURLPocket::update(void){
    RandomVariable& rng = RandomVariable::randomVariableInstance();
    
    //update tip VCV matrces, omegas, and means
    for(int k = 0; k < BURL::numberOfTips; k++){
        if(tipVCVConditioned[k] == false){
            BURL::updatableTips[k]->drawVarianceBartlett(&rng);
            BURL::updatableTips[k]->completeVarianceDraw();
            BURL::updatableTips[k]->drawOmega();
            BURL::prepareMeanDraw(k);
        }
    }
        
    BURL::jointMeanSweep();
    
    //update missing data
    for(TipModelInterface* t : BURL::updatableTips)
        t->update();

    accummulateConditionalProbability();
    
    return std::numeric_limits<double>::max();
}
