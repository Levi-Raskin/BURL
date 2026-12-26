#include "ParameterIntraspecificVarianceGibbs.hpp"
#include "ParameterIntraspecificMean.hpp"
#include "Eigen/Dense"
#include "Msg.hpp"
#include "Model.hpp"
#include "IntraspecificHyperParameter.hpp"
#include "Probability.hpp"
#include "RandomVariable.hpp"

#include <cmath>
#include <iostream>
#include <limits>

ParameterIntraspecificVarianceGibbs::ParameterIntraspecificVarianceGibbs(double prob, std::string n, Eigen::MatrixXd* data, Model* p, const IntraspecificHyperParameter* h) : ParameterMatrix(prob, n),
    model(p),
    mean(nullptr),
    hyper(h),
    tipData(data),
    version(0),
    inverseVersion(std::numeric_limits<unsigned long>::max()),
    hyperVersion(h->getVersion()),
    cachedlnP(-std::numeric_limits<double>::infinity()),
    omega(1.0),
    savedOmega(1.0),
    useCachedLnP(false),
    dataMomentsDirty(true),
    numAcceptances(0),
    numRejections(0),
    numtraits((int)data->cols()),
    nObs((int)data->rows()){
    
    RandomVariable& rng = RandomVariable::randomVariableInstance();

    dof  = numtraits + IntraspecificHyperParameter::dofOffset; //such that the mean is the scale matrix
    dofN = dof + nObs;    //degrees of freedom of the full conditional; constant

    // Sigma_i | omega_i, Psi0 ~ IW(omega_i * Psi0, dof). The pieces that depend on Psi0 come from the hyper-parameter
    // and are refreshed when it changes; setOmega rescales them by omega.
    psiBase           = hyper->getPsi();
    psiBaseCholLower  = hyper->getPsiCholLower();
    lnIWnormConstBase = hyper->getLnNormConst();

    centered.resize(nObs, numtraits);
    centeredScatter.resize(numtraits, numtraits);
    psiN.resize(numtraits, numtraits);
    psiNCholLower.resize(numtraits, numtraits);
    bartlett.resize(numtraits, numtraits);
    cholLower.resize(numtraits, numtraits);
    savedCholLower.resize(numtraits, numtraits);
    scratchMat.resize(numtraits, numtraits);
    lnPScratch.resize(numtraits, numtraits);
    dataMean.resize(numtraits);
    meanDiff.resize(numtraits);
    
    setOmega(hyper->drawOmega(&rng)); // start from a draw of the hyper-prior
    savedOmega = omega;

    refreshDataMoments();
    Eigen::MatrixXd start = (psi + centeredScatter) / (dofN - numtraits - 1.0);
    value.push_back(start);
    value.push_back(start);

    refreshFactorization();
    savedCholLower = cholLower;
    savedLogDet    = logDet;
}

bool ParameterIntraspecificVarianceGibbs::getAdaptiveProposalActive(void){
    return false;
}

const Eigen::MatrixXd& ParameterIntraspecificVarianceGibbs::getValue(void) {
    return value[0];
}

double ParameterIntraspecificVarianceGibbs::lnProbability(void){
    // ln p(Sigma | omega, Psi0); the prior on omega and Psi0 belongs to the model that owns the hyper-parameters
    syncScale();
    if(useCachedLnP == false){
        cachedlnP = Probability::InverseWishart::lnPdfFromCholesky(cholLower, logDet, psiCholLower, dof, lnIWnormConst, lnPScratch);
        useCachedLnP = true;
    }
    return cachedlnP;
}

void ParameterIntraspecificVarianceGibbs::print(void){
}

double ParameterIntraspecificVarianceGibbs::update(void){
    RandomVariable& rng = RandomVariable::randomVariableInstance();
    drawBartlettFactor(&rng);
    completeGibbsDraw();
    updateOmega(cholLower);
    return std::numeric_limits<double>::max(); //this is a gibbs update, hence should always be accepted
}

void ParameterIntraspecificVarianceGibbs::drawBartlettFactor(RandomVariable* rng){
    Probability::InverseWishart::bartlettFactor(rng, bartlett, dofN);
}

void ParameterIntraspecificVarianceGibbs::completeGibbsDraw(void){

    syncScale();
    refreshDataMoments();

    meanDiff = dataMean - mean->getValue();
    psiN     = centeredScatter;
    psiN.noalias() += ((double)nObs) * meanDiff * meanDiff.transpose();
    psiN     += psi;

    lltPsiN.compute(psiN);
    if(lltPsiN.info() != Eigen::Success)
        Msg::error("posterior scale matrix is not positive definite for " + parmName);
    psiNCholLower = lltPsiN.matrixL();

    Probability::InverseWishart::rvFromBartlett(value[0], scratchMat, psiNCholLower, bartlett);

    refreshFactorization();
    useCachedLnP = false;
    version++;
}

// Makes this parameter carry another parameter's VCV (BURLSharedVCV mirrors its shared VCV into every tip). The data
// moments and the saved state are not touched: the caller commits or reverts the copy like any other draw.
void ParameterIntraspecificVarianceGibbs::copyStateFrom(ParameterIntraspecificVarianceGibbs& src){
    value[0]  = src.value[0];
    cholLower = src.cholLower;
    logDet    = src.logDet;
    inverse   = src.getInverse();
    setOmega(src.omega);        // psi, its Cholesky factor, the normalizing constant; invalidates the cached prior
    version++;
    inverseVersion = version;   // the copied inverse belongs to the copied VCV
}

void ParameterIntraspecificVarianceGibbs::refreshBase(void){
    if(hyperVersion == hyper->getVersion())
        return;
    psiBase           = hyper->getPsi();
    psiBaseCholLower  = hyper->getPsiCholLower();
    lnIWnormConstBase = hyper->getLnNormConst();
    hyperVersion      = hyper->getVersion();
}

void ParameterIntraspecificVarianceGibbs::syncScale(void){
    if(hyperVersion != hyper->getVersion())
        setOmega(omega);
}

void ParameterIntraspecificVarianceGibbs::setOmega(double w){
    refreshBase();
    if(!(w > 0.0) || !std::isfinite(w))
        Msg::error("omega must be positive and finite for " + parmName);

    // psi = omega * psiBase, so chol(psi) = sqrt(omega) chol(psiBase) and ln|psi| = ln|psiBase| + p ln(omega);
    // the IW normalizing constant contains (dof / 2) ln|psi|
    omega         = w;
    psi           = omega * psiBase;
    psiCholLower  = std::sqrt(omega) * psiBaseCholLower;
    lnIWnormConst = lnIWnormConstBase + 0.5 * dof * numtraits * std::log(omega);
    useCachedLnP  = false;
}

void ParameterIntraspecificVarianceGibbs::updateOmega(const Eigen::MatrixXd& sigmaCholLower){
    RandomVariable& rng = RandomVariable::randomVariableInstance();

    // omega | Sigma ~ Gamma(shape = a + dof * p / 2, rate = a + tr(Psi0 Sigma^-1) / 2)
    // with tr(Psi0 Sigma^-1) = || L_Sigma^-1 L_Psi0 ||_F^2
    syncScale();
    scratchMat = psiBaseCholLower;
    sigmaCholLower.triangularView<Eigen::Lower>().solveInPlace(scratchMat);

    const double a     = hyper->getShape();
    const double shape = a + 0.5 * dof * numtraits;
    const double rate  = a + 0.5 * scratchMat.squaredNorm();
    setOmega(Probability::Gamma::rv(&rng, shape, rate));
}

const Eigen::MatrixXd& ParameterIntraspecificVarianceGibbs::getInverse(void){
    if(inverseVersion != version){
        inverse.setIdentity(numtraits, numtraits);
        cholLower.triangularView<Eigen::Lower>().solveInPlace(inverse);
        cholLower.transpose().triangularView<Eigen::Upper>().solveInPlace(inverse);
        inverseVersion = version;
    }
    return inverse;
}

void ParameterIntraspecificVarianceGibbs::syncNumObservations(void){
    nObs = (int)tipData->rows();
    dofN = dof + nObs;
    centered.resize(nObs, numtraits);
    dataMomentsDirty = true;
}

void ParameterIntraspecificVarianceGibbs::refreshDataMoments(void){
    if(dataMomentsDirty == false)
        return;
    if(nObs == 0){
        dataMean.setZero();
        centeredScatter.setZero();
        dataMomentsDirty = false;
        return;
    }
    dataMean = tipData->colwise().mean();
    centered = tipData->rowwise() - dataMean.transpose();
    scratchMat.setZero();
    scratchMat.selfadjointView<Eigen::Lower>().rankUpdate(centered.transpose());
    centeredScatter = scratchMat.selfadjointView<Eigen::Lower>();
    dataMomentsDirty = false;
}

void ParameterIntraspecificVarianceGibbs::refreshFactorization(void){
    lltValue.compute(value[0]);
    if(lltValue.info() != Eigen::Success)
        Msg::error("intraspecific VCV is not positive definite for " + parmName);
    cholLower = lltValue.matrixL();
    logDet    = 2.0 * cholLower.diagonal().array().log().sum();
}

// Sets the VCV and omega and brings everything derived from them (Cholesky factor, log-determinant, inverse, IW scale
// and normalizing constant, saved copies) in line, so the parameter can be held fixed at (m, w).
void ParameterIntraspecificVarianceGibbs::pinState(const Eigen::MatrixXd& m, double w){
    value[0] = value[1] = m;
    refreshFactorization();
    savedCholLower = cholLower;
    savedLogDet    = logDet;
    setOmega(w);
    savedOmega     = omega;
    version++;                  // the inverse is rebuilt lazily from the new Cholesky factor
}

void ParameterIntraspecificVarianceGibbs::refreshIWPosterior(void){
    syncScale();
    refreshDataMoments();       // imputation changes the data between sweeps
    meanDiff = dataMean - mean->getValue();
    psiN     = centeredScatter;
    psiN.noalias() += ((double)nObs) * meanDiff * meanDiff.transpose();
    psiN     += psi;
}

void ParameterIntraspecificVarianceGibbs::updateForAcceptance(void){
    numAcceptances++;
    value[1]       = value[0];
    savedCholLower = cholLower;
    savedLogDet    = logDet;
    savedOmega     = omega;
}

void ParameterIntraspecificVarianceGibbs::updateForRejection(void){
    numRejections++;
    value[0]     = value[1];
    cholLower    = savedCholLower;
    logDet       = savedLogDet;
    setOmega(savedOmega);       // restores psi, its Cholesky factor and the normalizing constant; invalidates the cached prior
    version++;
}
