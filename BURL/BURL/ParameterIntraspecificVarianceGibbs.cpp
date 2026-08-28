#include "ParameterIntraspecificVarianceGibbs.hpp"
#include "ParameterIntraspecificMean.hpp"
#include "Eigen/Dense"
#include "Msg.hpp"
#include "PhylogeneticModel.hpp"
#include "Probability.hpp"
#include "RandomVariable.hpp"

#include <iostream>
#include <limits>

ParameterIntraspecificVarianceGibbs::ParameterIntraspecificVarianceGibbs(double prob, std::string n, Eigen::MatrixXd* data, PhylogeneticModel* p) : ParameterMatrix(prob, n),
    model(p),
    mean(nullptr),
    tipData(data),
    version(0),
    cachedlnP(-std::numeric_limits<double>::infinity()),
    useCachedLnP(false),
    dataMomentsDirty(true),
    numAcceptances(0),
    numRejections(0),
    numtraits((int)data->cols()),
    nObs((int)data->rows()){

    dof  = numtraits + 2; //such that the mean is the scale matrix
    dofN = dof + nObs;    //degrees of freedom of the full conditional; constant

    psi = Eigen::MatrixXd::Constant(numtraits, numtraits, 1e-6);
    psi.diagonal().array() = 1.0;

    // Constant pieces of the IW prior, computed once instead of once per call
    psiCholLower  = psi.llt().matrixL();
    lnIWnormConst = Probability::InverseWishart::lnNormalizingConstant(psi, dof);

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
    //prior probability of sigma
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
    return std::numeric_limits<double>::max(); //this is a gibbs update, hence should always be accepted
}

void ParameterIntraspecificVarianceGibbs::drawBartlettFactor(RandomVariable* rng){
    Probability::InverseWishart::bartlettFactor(rng, bartlett, dofN);
}

void ParameterIntraspecificVarianceGibbs::completeGibbsDraw(void){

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

void ParameterIntraspecificVarianceGibbs::updateForAcceptance(void){
    numAcceptances++;
    value[1]       = value[0];
    savedCholLower = cholLower;
    savedLogDet    = logDet;
}

void ParameterIntraspecificVarianceGibbs::updateForRejection(void){
    numRejections++;
    value[0]     = value[1];
    cholLower    = savedCholLower;
    logDet       = savedLogDet;
    useCachedLnP = false;
    version++;
}
