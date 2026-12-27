#include "Node.hpp"
#include "Msg.hpp"
#include "MultivariateBrownianMotionV2.hpp"
#include "Parameter.hpp"
#include "ParameterTree.hpp"
#include "Model.hpp"
#include "Probability.hpp"
#include "RandomVariable.hpp"
#include "UserSettings.hpp"

#include <cmath>
#include <iostream>
#include <limits>

MultivariateBrownianMotionV2::MultivariateBrownianMotionV2(void) : Model(),
    originalData(nullptr),
    treeParam(nullptr),
    root(nullptr),
    cachedLnL(-std::numeric_limits<double>::infinity()),
    cachedLnP(-std::numeric_limits<double>::infinity()),
    dof(0.0),
    log2Pi(std::log(2.0 * M_PI)),
    omega(1.0),
    lnIWnormConstBase(0.0),
    lnIWnormConst(0.0),
    evoLogDet(0.0),
    numContrasts(0),
    numberOfInternalNodes(0),
    numberOfNodes(0),
    numberOfTips(0),
    numberOfTraits(0){
    
}

void MultivariateBrownianMotionV2::addData(const std::vector<std::string>& rn, Eigen::MatrixXd* data, const Tree& tree){
    RandomVariable& rng = RandomVariable::randomVariableInstance();
    
    originalData = data;
    originalDataRownames = rn;
        
    // ── Data dimensions ──────────────────────────────────────────────────────
    numberOfTraits = (int)originalData->cols();
    numberOfTips   = (int)originalData->rows();

    // ── Tree setup (the tree is fixed; the model keeps its own copy) ─────────
    treeParam = new ParameterTree(0.0, tree, 10.0);
    treeParam->setParmPrintConsole(false);
    parameters.push_back(treeParam);

    Tree* modelTree = treeParam->getTree();
    modelTree->initializeDownPassSequence();
    dpseq                 = modelTree->getDownPassSequence();
    root                  = modelTree->getRoot();
    numberOfNodes         = (int)dpseq.size();
    numberOfInternalNodes = numberOfNodes - numberOfTips;

    // ── Node-indexed storage ─────────────────────────────────────────────────
    int maxNodeIndex = 0;
    for(Node* n : dpseq)
        maxNodeIndex = std::max(maxNodeIndex, n->getIndex());
    branchLength.assign(maxNodeIndex + 1, 0.0);
    nodeVals.resize(maxNodeIndex + 1);
    modifiedBranches.reserve(dpseq.size());

    // The tree never changes, so its branch lengths are read exactly once.
    for(Node* n : dpseq)
        if(n != root)
            branchLength[n->getIndex()] = modelTree->getBranchLength(n, n->getAncestor());

    // ── Tip data ─────────────────────────────────────────────────────────────
    tipData.resize(numberOfTips, numberOfTraits);
    populateObservedData();

    // ── Contrast computation scratch space ───────────────────────────────────
    contrastScatterMatrix.resize(numberOfTraits, numberOfTraits);
    contrasts.resize(numberOfTraits, numberOfInternalNodes);
    numContrasts = 0;
    scratch.resize(numberOfTraits, numberOfInternalNodes);
    
    // ── Buffers for the variance-covariance matrix ───────────────────────────
    varianceCovarianceMatrix = Eigen::MatrixXd::Identity(numberOfTraits, numberOfTraits);
    evoChol.resize(numberOfTraits, numberOfTraits);
    psiN.resize(numberOfTraits, numberOfTraits);
    psiNCholLower.resize(numberOfTraits, numberOfTraits);
    bartlett.resize(numberOfTraits, numberOfTraits);
    sigmaScratch.resize(numberOfTraits, numberOfTraits);
    omegaScratch.resize(numberOfTraits, numberOfTraits);
    lnPScratch.resize(numberOfTraits, numberOfTraits);
    
    // ── IW prior: Sigma ~ IW(omega * psiBase, dof), omega ~ Gamma ─────────────
    dof               = numberOfTraits + 2; //such that the mean is the scale matrix
    psiBase           = Eigen::MatrixXd::Identity(numberOfTraits, numberOfTraits);
    psiBaseCholLower  = psiBase.llt().matrixL();
    lnIWnormConstBase = Probability::InverseWishart::lnNormalizingConstant(psiBase, dof);
    setOmega(Probability::Gamma::rv(&rng, omegaPriorShape, omegaPriorRate));

    // ── Initial state: Sigma from its full conditional ───────────────────────
    instantiateIndependentContrasts();
    updateVarianceCovarianceMatrix();
}


MultivariateBrownianMotionV2::~MultivariateBrownianMotionV2(void){
    delete treeParam;
}

std::vector<std::string> MultivariateBrownianMotionV2::getParameterNames(void){
    std::vector<std::string> parmValues;
    
    //variance covariance matrix
    for(int i = 0; i < numberOfTraits; i++)
        for(int j = 0; j < numberOfTraits; j++)
            parmValues.push_back("evo_vcv_(" + UserSettings::userSettings().getTraitLabel(i) + "," + UserSettings::userSettings().getTraitLabel(j) + ")");

    //hyper-prior on the scale of the variance covariance matrix
    //(named so that it does not start with "evo_vcv", which the coverage check parses as an (i,j) element)
    parmValues.push_back("evo_omega");

    return parmValues;
}

std::vector<double> MultivariateBrownianMotionV2::getParameterString(void){
    std::vector<double> parmValues;
    for(int i = 0; i < numberOfTraits; i++)
        for(int j = 0; j < numberOfTraits; j++)
            parmValues.push_back(varianceCovarianceMatrix(i,j));
    parmValues.push_back(omega);
    return parmValues;
}

double MultivariateBrownianMotionV2::lnLikelihood(void){
    // Sum over contrasts of MVN(0, Sigma) log densities:
    //   -0.5 * n * (p log(2 pi) + log|Sigma|) - 0.5 * sum_i c_i' Sigma^-1 c_i,  with c_i' Sigma^-1 c_i = |L^-1 c_i|^2
    scratch.leftCols(numContrasts) = contrasts.leftCols(numContrasts);
    evoChol.triangularView<Eigen::Lower>().solveInPlace(scratch.leftCols(numContrasts));
    const double traceSum = scratch.leftCols(numContrasts).squaredNorm();

    cachedLnL = -0.5 * numContrasts * (numberOfTraits * log2Pi + evoLogDet) - 0.5 * traceSum;
    return cachedLnL;
}

void MultivariateBrownianMotionV2::instantiateIndependentContrasts(void){
    modifiedBranches.clear();
    numContrasts = 0;   // reset column counter instead of contrasts.clear()

    for(Node* n : dpseq){
        int nIdx = n->getIndex();

        if(n->getIsTip() == false){
            const std::vector<Node*>& nDesc = n->getDescendants();
            const Eigen::VectorXd& x0 = nodeVals[nDesc[0]->getIndex()];
            const Eigen::VectorXd& x1 = nodeVals[nDesc[1]->getIndex()];
            double v0 = branchLength[nDesc[0]->getIndex()];
            double v1 = branchLength[nDesc[1]->getIndex()];
            double blSum = v0 + v1;
            double invBlSum = 1.0 / blSum;

            // write directly into the preallocated column — no allocation
            contrasts.col(numContrasts).noalias() = (x1 - x0) / std::sqrt(blSum);
            numContrasts++;

            nodeVals[nIdx] = ( v1*x0 + v0*x1 ) * invBlSum;

            if(n != root){
                double origBL = branchLength[nIdx];
                modifiedBranches.emplace_back(nIdx, origBL);
                branchLength[nIdx] = origBL + (v0 * v1) * invBlSum;
            }

        }else{
            nodeVals[nIdx] = tipData.row(nIdx);
        }
    }

    for(auto& [idx, origVal] : modifiedBranches)
        branchLength[idx] = origVal;
}

double MultivariateBrownianMotionV2::lnPriorProbability(void){
//    cachedLnP  = treeParam->lnProbability();
    cachedLnP  = 0.0intra_Lambda_;
    cachedLnP += Probability::InverseWishart::lnPdfFromCholesky(evoChol, evoLogDet, psiCholLower, dof, lnIWnormConst, lnPScratch);
    cachedLnP += Probability::Gamma::lnPdf(omegaPriorShape, omegaPriorRate, omega);
    return cachedLnP;
}

void MultivariateBrownianMotionV2::populateObservedData(void){
    
    for(int j = 0; j < originalDataRownames.size(); j++){
        int scratchIdx = -1;
        //find the tip associated with s
        const std::string& s = originalDataRownames[j];
        for(int i = 0; i < numberOfNodes; i++){
            Node* n = dpseq[i];
            if(n->getName() == s){
                scratchIdx = n->getIndex();
                tipData.row(scratchIdx) = originalData->row(j);
                break;
            }
        }
        if(scratchIdx == -1)
            Msg::error("Could not find tip " + s + " in tree");
    }
}

void MultivariateBrownianMotionV2::print(void){
    for(Parameter* p : parameters)
        if(p->getParmPrintConsole() == true)
            std::cout << p->getName() << ": " << p->getAcceptanceRatio() << " " << p->getAdaptiveProposalActive() << " | ";
    std::cout << std::endl;
}

void MultivariateBrownianMotionV2::refreshEvoFactorization(void){
    lltEvo.compute(varianceCovarianceMatrix);
    if(lltEvo.info() != Eigen::Success)
        Msg::error("the evolutionary VCV is not positive definite");
    evoChol   = lltEvo.matrixL();
    evoLogDet = 2.0 * evoChol.diagonal().array().log().sum();
}

void MultivariateBrownianMotionV2::refreshIWPosterior(void){
    // Sigma | omega, contrasts ~ IW(omega * psiBase + sum_i c_i c_i', dof + numContrasts)
    contrastScatterMatrix.setZero();
    contrastScatterMatrix.selfadjointView<Eigen::Lower>().rankUpdate(contrasts.leftCols(numContrasts));
    
    psiN = contrastScatterMatrix.selfadjointView<Eigen::Lower>();
    psiN += omega * psiBase;

    lltPsiN.compute(psiN);
    if(lltPsiN.info() != Eigen::Success)
        Msg::error("posterior scale matrix for the evolutionary VCV is not positive definite");
    psiNCholLower = lltPsiN.matrixL();
}

void MultivariateBrownianMotionV2::setOmega(double w){
    omega         = w;
    psiCholLower  = std::sqrt(omega) * psiBaseCholLower;
    // |omega * psiBase|^(dof/2) contributes (dof * p / 2) * log(omega) to the normalizing constant
    lnIWnormConst = lnIWnormConstBase + 0.5 * dof * numberOfTraits * std::log(omega);
}

double MultivariateBrownianMotionV2::update(void){
    // one Gibbs scan: Sigma | omega, contrasts, then omega | Sigma. Both draws are always accepted.
    updatedParameter = nullptr;
    instantiateIndependentContrasts();
    updateVarianceCovarianceMatrix();
    updateOmega(evoChol);
    return std::numeric_limits<double>::max();
}

void MultivariateBrownianMotionV2::updateForAcceptance(void){
    // nothing to commit: every move of this model is a Gibbs draw
}

void MultivariateBrownianMotionV2::updateForRejection(void){
    // nothing to revert: every move of this model is a Gibbs draw that is always accepted
}

void MultivariateBrownianMotionV2::updateOmega(const Eigen::MatrixXd& sigmaCholLower){
    RandomVariable& rng = RandomVariable::randomVariableInstance();

    // omega | Sigma ~ Gamma(shape = a + dof * p / 2, rate = b + tr(psiBase Sigma^-1) / 2)
    // with tr(psiBase Sigma^-1) = || L_Sigma^-1 L_psiBase ||_F^2
    omegaScratch = psiBaseCholLower;
    sigmaCholLower.triangularView<Eigen::Lower>().solveInPlace(omegaScratch);

    const double shape = omegaPriorShape + 0.5 * dof * numberOfTraits;
    const double rate  = omegaPriorRate  + 0.5 * omegaScratch.squaredNorm();
    setOmega(Probability::Gamma::rv(&rng, shape, rate));
}

void MultivariateBrownianMotionV2::updateVarianceCovarianceMatrix(void){
    RandomVariable& rng = RandomVariable::randomVariableInstance();
    
    refreshIWPosterior();

    Probability::InverseWishart::bartlettFactor(&rng, bartlett, dof + numContrasts);
    Probability::InverseWishart::rvFromBartlett(varianceCovarianceMatrix, sigmaScratch, psiNCholLower, bartlett);

    refreshEvoFactorization();
}
