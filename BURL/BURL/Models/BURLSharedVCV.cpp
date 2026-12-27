#include "Msg.hpp"
#include "MultivariateBrownianMotionV2.hpp"
#include "IntraspecificHyperParameter.hpp"
#include "RandomVariable.hpp"
#include "ParameterIntraspecificMean.hpp"
#include "ParameterIntraspecificVarianceGibbs.hpp"
#include "BURLSharedVCV.hpp"
#include "ThreadPool.hpp"
#include "TipModelInterface.hpp"
#include "UserSettings.hpp"

#include <string>
#include <vector>

BURLSharedVCV::BURLSharedVCV(Tree* backbone, const std::vector<std::string>& datRN, Eigen::MatrixXd* dat) : BURL(backbone, datRN, dat),
    sharedVariance(nullptr),
    zeroMean(nullptr){

    if(updatableTips.empty() == true)
        Msg::error("the shared intraspecific VCV needs at least one taxon with more than one observation");

    // serial by design: BURL may have started worker threads for its per-tip VCV block, which this model does not have
    delete pool;
    pool       = nullptr;
    numThreads = 1;

    // one row of residuals for every observation of every taxon that has intraspecific parameters
    int numResiduals = 0;
    for(TipModelInterface* t : updatableTips){
        residualRowOffset.push_back(numResiduals);
        numResiduals += t->getNumObservations();
    }
    pooledResiduals.resize(numResiduals, numberOfTraits);
    refreshResiduals();

    sharedVariance = new ParameterIntraspecificVarianceGibbs(1.0, "intra_vcv", &pooledResiduals, this, omegaHyper);
    sharedVariance->setParmPrintConsole(false);
    zeroMean = new ParameterIntraspecificMean(10.0, "intra_zero_mean", &pooledResiduals);
    zeroMean->setValue(Eigen::VectorXd::Zero(numberOfTraits));
    zeroMean->updateForAcceptance();
    sharedVariance->setMean(zeroMean);

    // start from a draw of the full conditional, as a tip does
    sharedVariance->update();
    sharedVariance->updateForAcceptance();

    for(TipModelInterface* t : tipModels)
        t->setReportsVariance(false);   // the model reports Sigma_w and omega_w once
    for(TipModelInterface* t : updatableTips){
        t->adoptVariance(*sharedVariance);
        t->commitVarianceDraw();        // the tip's saved state is the shared VCV too
    }
}

BURLSharedVCV::~BURLSharedVCV(void){
    delete sharedVariance;
    delete zeroMean;
}

#pragma mark - Output

// evolutionary VCV and omega, then the shared intraspecific VCV and omega, then each tip's mean (and imputed values)
std::vector<std::string> BURLSharedVCV::getParameterNames(void){
    std::vector<std::string> parmNames = MultivariateBrownianMotionV2::getParameterNames();
    omegaHyper->appendNames(parmNames);
    for(int i = 0; i < numberOfTraits; i++)
        for(int j = 0; j < numberOfTraits; j++)
            parmNames.push_back("intra_vcv_(" + UserSettings::userSettings().getTraitLabel(i) + "," + UserSettings::userSettings().getTraitLabel(j) + ")");
    parmNames.push_back("intra_omega");
    for(TipModelInterface* t : tipModels){
        std::vector<std::string> n = t->getParameterNames();
        parmNames.insert(parmNames.end(), n.begin(), n.end());
    }
    return parmNames;
}

std::vector<double> BURLSharedVCV::getParameterString(void){
    parmValues = MultivariateBrownianMotionV2::getParameterString();
    omegaHyper->appendValues(parmValues);
    const Eigen::MatrixXd& sigmaW = sharedVariance->getValue();
    for(int i = 0; i < numberOfTraits; i++)
        for(int j = 0; j < numberOfTraits; j++)
            parmValues.push_back(sigmaW(i, j));
    parmValues.push_back(sharedVariance->getOmega());
    for(TipModelInterface* t : tipModels){
        scratchVec = t->getParameterString();
        parmValues.insert(parmValues.end(), scratchVec.begin(), scratchVec.end());
    }
    return parmValues;
}

#pragma mark - Probability calculations

// The likelihood is BURL's: every tip evaluates its own data under its copy of Sigma_w. The prior is not: each tip's
// copy carries a prior term of its own, which would count the shared prior once per tip, so it is taken from the
// shared parameter alone.
double BURLSharedVCV::lnPriorProbability(void){
    if(evoLnPDirty == true){
        evoLnPCached = MultivariateBrownianMotionV2::lnPriorProbability();
        evoLnPDirty  = false;
    }
    return evoLnPCached + sharedVariance->lnProbability() + omegaHyper->lnPriorOfOmega(sharedVariance->getOmega()) + omegaHyper->lnPriorOfHyper();
}

#pragma mark - Proposal mechanisms

// Residuals of every observation from its tip's current mean, imputed values included.
void BURLSharedVCV::refreshResiduals(void){
    for(int k = 0; k < (int)updatableTips.size(); k++){
        TipModelInterface*     tip = updatableTips[k];
        const Eigen::MatrixXd& y   = tip->getCompleteData();
        pooledResiduals.middleRows(residualRowOffset[k], y.rows()) = y.rowwise() - tip->getTipMean().transpose();
    }
}

// Where BURL's sweep draws every tip's VCV: one draw of Sigma_w and omega_w from the pooled residuals, copied into every
// tip, then the factorizations of the tips' mean full conditionals (which now all use the same Sigma_w^-1).
void BURLSharedVCV::drawTipBlock(void){
    refreshResiduals();
    sharedVariance->markDataDirty();
    sharedVariance->update();       // Sigma_w | residuals, omega_w; then omega_w | Sigma_w

    for(TipModelInterface* t : updatableTips)
        t->adoptVariance(*sharedVariance);
    for(int k = 0; k < (int)updatableTips.size(); k++)
        prepareMeanDraw(k);
}

void BURLSharedVCV::collectOmegaStatistics(void){
    omegaScratch.assign(1, sharedVariance->getOmega());
    precisionScratch = sharedVariance->getOmega() * sharedVariance->getInverse();
}

void BURLSharedVCV::updateForAcceptance(void){
    BURL::updateForAcceptance();
    if(lastMove == MOVE_SWEEP)
        sharedVariance->updateForAcceptance();
}

void BURLSharedVCV::updateForRejection(void){
    BURL::updateForRejection();     // the tips go back to their saved copies of the previous Sigma_w
    if(lastMove == MOVE_SWEEP)
        sharedVariance->updateForRejection();
}
