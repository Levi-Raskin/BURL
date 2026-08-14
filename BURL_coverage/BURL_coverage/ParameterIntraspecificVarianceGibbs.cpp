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

    // Every buffer used in the hot path is sized here so that no MCMC cycle
    // ever hits the allocator.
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

    // Starting value. The old code drew from the prior, but an inverse
    // Wishart with dof = p + 2 is maximally diffuse and routinely produces a
    // numerically singular matrix (its Cholesky factorization fails outright
    // for p >= 6). TipModelV2 immediately overwrites this with a draw from
    // the full conditional anyway, so start at the conditional posterior mean
    // given mu = ybar: (psi + Sc)/(nObs + 1). Always positive definite,
    // always well conditioned, and consumes no random numbers.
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

/* The only RNG-consuming half of the draw. Kept separate so BURL can draw
   the Bartlett factors for every taxon on the master thread and then farm
   the linear algebra out to the pool without ever touching the RNG from a
   worker. */
void ParameterIntraspecificVarianceGibbs::drawBartlettFactor(RandomVariable* rng){
    Probability::InverseWishart::bartlettFactor(rng, bartlett, dofN);
}

/* No RNG, no globals, writes only to this object -> safe to run on a worker
   thread concurrently with the same call on other taxa. */
void ParameterIntraspecificVarianceGibbs::completeGibbsDraw(void){

    refreshDataMoments();

    // sum_i (y_i - mu)(y_i - mu)^T = Sc + n (ybar - mu)(ybar - mu)^T
    // O(p^2) instead of the O(n p^2) loop of rank-1 outer products, and
    // numerically better behaved than the sum-of-squares expansion.
    meanDiff = dataMean - mean->getValue();
    psiN     = centeredScatter;
    psiN.noalias() += ((double)nObs) * meanDiff * meanDiff.transpose();
    psiN     += psi;

    lltPsiN.compute(psiN);
    if(lltPsiN.info() != Eigen::Success)
        Msg::error("posterior scale matrix is not positive definite for " + parmName);
    psiNCholLower = lltPsiN.matrixL();

    // Bartlett identity: no psiN.inverse(), no inverse of the draw.
    Probability::InverseWishart::rvFromBartlett(value[0], scratchMat, psiNCholLower, bartlett);

    refreshFactorization();
    useCachedLnP = false;
    version++;
}

/* Centred scatter and mean of the (imputation-completed) data. Only redone
   when the imputed cells actually move. */
void ParameterIntraspecificVarianceGibbs::refreshDataMoments(void){
    if(dataMomentsDirty == false)
        return;
    dataMean = tipData->colwise().mean();
    centered = tipData->rowwise() - dataMean.transpose();
    scratchMat.setZero();
    scratchMat.selfadjointView<Eigen::Lower>().rankUpdate(centered.transpose());
    centeredScatter = scratchMat.selfadjointView<Eigen::Lower>();
    dataMomentsDirty = false;
}

/* A draw from a diffuse inverse Wishart can occasionally be too
   ill-conditioned to factorize (its condition number is the square of the
   Bartlett factor's). Nudging the diagonal is far preferable to aborting a
   hundred-million-cycle run; if even a 1e-8 relative ridge does not help,
   something is genuinely wrong and we do stop. */
void ParameterIntraspecificVarianceGibbs::refreshFactorization(void){
    lltValue.compute(value[0]);
    if(lltValue.info() != Eigen::Success){
        const double scale = value[0].diagonal().cwiseAbs().mean();
        double jitter = 1e-12 * (scale > 0.0 ? scale : 1.0);
        for(int attempt = 0; attempt < 5 && lltValue.info() != Eigen::Success; attempt++){
            value[0].diagonal().array() += jitter;
            lltValue.compute(value[0]);
            jitter *= 100.0;
        }
        if(lltValue.info() != Eigen::Success)
            Msg::error("intraspecific VCV is not positive definite for " + parmName);
    }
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
