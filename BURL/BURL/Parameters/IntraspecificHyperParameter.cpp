#include "IntraspecificHyperParameter.hpp"
#include "Msg.hpp"
#include "Probability.hpp"
#include "RandomVariable.hpp"
#include "UserSettings.hpp"
#include "Utility.hpp"

#include <algorithm>
#include <cmath>

IntraspecificHyperParameter::IntraspecificHyperParameter(int p, double scale) :
    version(0),
    lnNormConst(0.0),
    lnPriorPsi(0.0),
    shape(1.0),
    dof((double)p + dofOffset),
    priorDof((double)p + dofOffset),
    numTraits(p){

    if(!(scale > 0.0) || !std::isfinite(scale))
        Msg::error("the intraspecific scale prior must be positive and finite");

    const int numShapes = 48;
    const double lo = std::log(0.25);
    const double hi = std::log(50.0);
    for(int k = 0; k < numShapes; k++)
        shapeGrid.push_back(std::exp(lo + (hi - lo) * (double)k / (double)(numShapes - 1)));
    shape = nearestShape(2.0);

    priorScaleMatrix = (scale / priorDof) * Eigen::MatrixXd::Identity(p, p);
    priorPrecision   = (priorDof / scale) * Eigen::MatrixXd::Identity(p, p);
    psi              = scale * Eigen::MatrixXd::Identity(p, p);
    refresh();
}

void IntraspecificHyperParameter::appendNames(std::vector<std::string>& names) const {
    for(int i = 0; i < numTraits; i++)
        for(int j = 0; j < numTraits; j++)
            names.push_back("intra_Lambda_(" + UserSettings::userSettings().getTraitLabel(i) + "," + UserSettings::userSettings().getTraitLabel(j) + ")");
    names.push_back("intra_omega_shape");
}

void IntraspecificHyperParameter::appendValues(std::vector<double>& values) const {
    for(int i = 0; i < numTraits; i++)
        for(int j = 0; j < numTraits; j++)
            values.push_back(psi(i, j));
    values.push_back(shape);
}

double IntraspecificHyperParameter::drawOmega(RandomVariable* rng) const {
    return Probability::Gamma::rv(rng, shape, shape);
}

void IntraspecificHyperParameter::drawFromPrior(RandomVariable* rng){
    int k = (int)(rng->uniformRv() * (double)shapeGrid.size());
    if(k >= (int)shapeGrid.size())
        k = (int)shapeGrid.size() - 1;
    shape = shapeGrid[k];
    psi   = Probability::Wishart::rv(rng, &priorScaleMatrix, priorDof);
    refresh();
}

double IntraspecificHyperParameter::lnConditionalOrdinate(const Eigen::MatrixXd& psiStar, double a, const std::vector<double>& omegas, const Eigen::MatrixXd& weightedPrecision) const {
    double n, s, l;
    stats(omegas, n, s, l);
    const Eigen::MatrixXd scale = posteriorScale(weightedPrecision);
    return lnPmfShape(n, s, l)[shapeIndex(a)] + Probability::Wishart::lnPdf(&psiStar, &scale, priorDof + n * dof);
}

double IntraspecificHyperParameter::lnKernelShape(double a, double n, double s, double l) const {
    return n * a * std::log(a) - n * std::lgamma(a) + (a - 1.0) * l - a * s;
}

double IntraspecificHyperParameter::lnPriorOfHyper(void) const {
    return lnPriorPsi - std::log((double)shapeGrid.size());
}

double IntraspecificHyperParameter::lnPriorOfOmega(double w) const {
    return Probability::Gamma::lnPdf(shape, shape, w);
}

std::vector<double> IntraspecificHyperParameter::lnPmfShape(double n, double s, double l) const {
    std::vector<double> f(shapeGrid.size());
    for(size_t k = 0; k < shapeGrid.size(); k++)
        f[k] = lnKernelShape(shapeGrid[k], n, s, l);
    const double z = Utility::Math::logSumExp(f);
    for(double& x : f)
        x -= z;
    return f;
}

double IntraspecificHyperParameter::nearestShape(double a) const {
    int best = 0;
    for(int k = 1; k < (int)shapeGrid.size(); k++)
        if(std::fabs(std::log(shapeGrid[k] / a)) < std::fabs(std::log(shapeGrid[best] / a)))
            best = k;
    return shapeGrid[best];
}

Eigen::MatrixXd IntraspecificHyperParameter::posteriorScale(const Eigen::MatrixXd& weightedPrecision) const {
    Eigen::LLT<Eigen::MatrixXd> llt(priorPrecision + weightedPrecision);
    if(llt.info() != Eigen::Success)
        Msg::error("the posterior precision of the intraspecific scale matrix is not positive definite");
    const Eigen::MatrixXd scale = llt.solve(Eigen::MatrixXd::Identity(numTraits, numTraits));
    return 0.5 * (scale + scale.transpose());
}

void IntraspecificHyperParameter::refresh(void){
    Eigen::LLT<Eigen::MatrixXd> llt(psi);
    if(llt.info() != Eigen::Success)
        Msg::error("the intraspecific scale matrix is not positive definite");
    psiChol     = llt.matrixL();
    lnNormConst = Probability::InverseWishart::lnNormalizingConstant(psi, dof);
    lnPriorPsi  = Probability::Wishart::lnPdf(&psi, &priorScaleMatrix, priorDof);
    version++;
}

void IntraspecificHyperParameter::setState(const Eigen::MatrixXd& m, double a){
    if(m.rows() != numTraits || m.cols() != numTraits)
        Msg::error("the intraspecific scale matrix has the wrong dimensions");
    shapeIndex(a);
    psi   = m;
    shape = a;
    refresh();
}

int IntraspecificHyperParameter::shapeIndex(double a) const {
    for(int k = 0; k < (int)shapeGrid.size(); k++)
        if(std::fabs(shapeGrid[k] - a) <= 1e-9 * shapeGrid[k])
            return k;
    Msg::error("the omega shape must be a point of the shape grid");
    return -1;
}

void IntraspecificHyperParameter::stats(const std::vector<double>& omegas, double& n, double& s, double& l) const {
    n = (double)omegas.size();
    s = 0.0;
    l = 0.0;
    for(double w : omegas){
        s += w;
        l += std::log(w);
    }
}

void IntraspecificHyperParameter::update(RandomVariable* rng, const std::vector<double>& omegas, const Eigen::MatrixXd& weightedPrecision){
    if(omegas.empty())
        return;
    double n, s, l;
    stats(omegas, n, s, l);
    const std::vector<double> lnPmf = lnPmfShape(n, s, l);
    const double u = rng->uniformRv();
    double cum = 0.0;
    int k = 0;
    for(; k < (int)lnPmf.size() - 1; k++){
        cum += std::exp(lnPmf[k]);
        if(u < cum)
            break;
    }
    shape = shapeGrid[k];

    const Eigen::MatrixXd scale = posteriorScale(weightedPrecision);
    psi = Probability::Wishart::rv(rng, &scale, priorDof + n * dof);
    refresh();
}
