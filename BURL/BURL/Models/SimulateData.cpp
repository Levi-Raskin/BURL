#include "Msg.hpp"
#include "MultivariateBrownianMotionV2.hpp"
#include "ParameterIntraspecificVarianceGibbs.hpp"
#include "Node.hpp"
#include "IntraspecificHyperParameter.hpp"
#include "Probability.hpp"
#include "RandomVariable.hpp"
#include "ReadTSV.hpp"
#include "SimulateData.hpp"
#include "Tree.hpp"
#include "UserSettings.hpp"
#include "Utility.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <fstream>

SimulateData::SimulateData(bool fitSharedModel) :
    tree(nullptr),
    incrementedElapsed(0.0),
    incrementRunning(false),
    rankFileInitialized(false),
    rankBurninFraction(0.1),
    rankThinStride(1),
    trials(0){
    
    UserSettings& settings = UserSettings::userSettings();
    ntraits = settings.getNumTraits();
    
    //specify prior (must match the model)
    //  tip VCV:   Sigma_i | omega_i, Psi0 ~ IW(omega_i * Psi0, priorDOF), omega_i ~ Gamma(a, a), independently for each tip; Psi0 ~ Wishart
    //  evo VCV:   Sigma_evo | omega ~ IW(omega * psi, priorDOF), omega ~ Gamma(a, b)
    priorDOF = ntraits + 2;
    psi = Eigen::MatrixXd::Identity(ntraits, ntraits);
    sampledOmega = 1.0;
    omegaInCredInt = 0;
    tipOmegaInCredInt = 0;
    fitShared = fitSharedModel;
    sharedVCV = settings.getSharedVCV() && settings.getRankUniformTesting() && !fitShared;
    sharedOmegaInCredInt = 0;
    trueSharedOmega = 1.0;
    truePsi = Eigen::MatrixXd::Identity(ntraits, ntraits);
    trueHyperShape = 1.0;
    
    //preallocs
    nreps = settings.getNumReps();
    ntips = settings.getNumTips();
    nimp = settings.getNumImputed();
    nind = settings.getNumObserved();

    evoVCVRepCoverage.reserve(nreps);
    tipVCVRepCoverage.reserve(nreps);
    tipMeanRepCoverage.reserve(nreps);
    missingRepCoverage.reserve(nreps);
    totalRepCoverage.reserve(nreps);
    
    vcvInCredInt = Eigen::MatrixXi::Zero(ntraits, ntraits);
    tipMeanInCredInt = Eigen::MatrixXi::Zero(ntips, ntraits);
    sharedVCVInCredInt = Eigen::MatrixXi::Zero(ntraits, ntraits);

    for(int i = 0; i < ntips; i++)
        tipVCVInCredInt.push_back(Eigen::MatrixXi::Zero(ntraits, ntraits));
    
    imputedInCredInt = Eigen::VectorXi::Zero(nimp);
    
    for(int i = 0; i < ntips; i++)
        tipNames.push_back("t" + std::to_string(i));
}

void SimulateData::simulateData(void){
    trials++;
    rownames.clear();
    trueTipMeans.clear();
    trueTipVCVs.clear();
    trueTipOmegas.clear();
    tipNameToIndex.clear();
    trueMissingValues.clear();

    RandomVariable& rng = RandomVariable::randomVariableInstance();

    //---simulate tree---//
    if(tree != nullptr)
        delete tree;
    tree = new Tree(tipNames, 10.0);
//    tree = new Tree("(((Gorilla_beringei:2.558516,Gorilla_gorilla:2.558516):6.093717,((Homo_sapiens:0.568721,Neanderthal:0.538721):5.607159,(Pan_paniscus:2.333553,Pan_troglodytes:2.333553):3.842326):2.476353):6.480222,(Pongo_abelii:3.825854,Pongo_pygmaeus:3.825854):11.306601);");
//    ntips = tree->getNumTaxa();
        
    //---simulate evo VCV---//
    // hyper-prior first: omega ~ Gamma(a, b); then Sigma_evo | omega ~ IW(omega * psi, priorDOF)
    sampledOmega = Probability::Gamma::rv(&rng, MultivariateBrownianMotionV2::omegaPriorShape, MultivariateBrownianMotionV2::omegaPriorRate);
    Eigen::MatrixXd evoScale = sampledOmega * psi;
    sampledEvoVCV = Probability::InverseWishart::rv(&rng, evoScale, priorDOF);
    
    //---simulate data---//
    
    //mvBM
    std::vector<double> rootMean;
    for(int i = 0; i < ntraits; i++)
        rootMean.push_back(Probability::Normal::rv(&rng));
    std::map<Node*, std::vector<double>> simdat;
    std::vector<Node*> dpseq = tree->getDownPassSequence();
    for (auto i = dpseq.rbegin(); i != dpseq.rend(); i++){
        Node* n = *i;
        if(n == tree->getRoot()){
            simdat.insert({n,rootMean});
        }else{
            std::vector<double> ancMean =(simdat[n->getAncestor()]);
            Eigen::MatrixXd var = sampledEvoVCV * tree->getBranchLength(n, n->getAncestor());
            std::vector<double> draw = Probability::MultivariateNormal::rv(&rng, ancMean, &var);
            simdat.insert({n,draw});
        }
    }

    //filter out means
    std::vector<std::vector<double>> taxDat;
    std::vector<std::string> taxNames;
    for(auto a : simdat){
        if(a.first->getIsTip() == true){
            taxNames.push_back(a.first->getName());
            taxDat.push_back(a.second);
        }
    }

    IntraspecificHyperParameter trueHyper(ntraits, IntraspecificHyperParameter::defaultPriorScale);
    trueHyper.drawFromPrior(&rng);
    truePsi        = trueHyper.getPsi();
    trueHyperShape = trueHyper.getShape();

    //add tip VCVs and simulate data at tips
    //vector of tip means
    Eigen::MatrixXd dat = Utility::EigenUtils::vectorMatrix2Eigen(taxDat);
        
    //shared intraspecific VCV model: one VCV, with its own hyper-prior draw, for every tip
    if(sharedVCV == true){
        trueSharedOmega = trueHyper.drawOmega(&rng);
        trueSharedVCV = Probability::InverseWishart::rv(&rng, trueSharedOmega * truePsi, priorDOF);
    }

    //sample individuals at each tip
    data = Eigen::MatrixXd::Zero(ntips*nind, ntraits);
    int idx = 0;
    for(int i = 0; i < ntips; i++){
        //sample tip VCV: hyper-prior first, omega_i ~ Gamma(a, a); then Sigma_i | omega_i, Psi0 ~ IW(omega_i * Psi0, priorDOF)
        Eigen::VectorXd mu0 = Eigen::VectorXd::Zero(ntraits);
        double tipOmega = trueSharedOmega;
        Eigen::MatrixXd tipVCV;
        if(sharedVCV == true){
            tipVCV = trueSharedVCV;
        }else{
            tipOmega = trueHyper.drawOmega(&rng);
            Eigen::MatrixXd tipScale = tipOmega * truePsi;
            tipVCV = Probability::InverseWishart::rv(&rng, tipScale, priorDOF);
        }

        std::string tipName = taxNames[i];
        Eigen::VectorXd tipMean = dat.row(i);
        
        std::vector<std::string> colnames = {};
        for(int j =0; j < ntraits; j++)
            colnames.push_back("trait" + std::to_string(j));

        // Store true values
        trueTipMeans[tipName] = tipMean;
        if(sharedVCV == false){
            trueTipVCVs[tipName] = tipVCV;
            trueTipOmegas[tipName] = tipOmega;
        }
        tipNameToIndex[tipName] = i;
        
        for(int j = 0; j < nind; j++){
            Eigen::VectorXd tmprow = Probability::MultivariateNormal::rv(&rng, tipMean, &tipVCV);
            data.row(idx) = tmprow;
            rownames.push_back(tipName);
            idx++;
        }
    }

    //---add missing elements---//
    auto canBeMissing = [&](int r, int c){
        if(trueMissingValues.count({r, c}) > 0)
            return false;
        const int first = (r / nind) * nind;
        int observedInTaxon = 0;
        for(int k = first; k < first + nind; k++)
            if(std::isnan(data(k, c)) == false)
                observedInTaxon++;
        int observedInRow = 0;
        for(int j = 0; j < (int)data.cols(); j++)
            if(std::isnan(data(r, j)) == false)
                observedInRow++;
        return observedInTaxon > 1 && observedInRow > 1;
    };
    for(int i =0; i < nimp; i++){
        int missingI, missingJ;
        int cnt = 0;
        do {
            missingI = (int)(rng.uniformRv() * data.rows());
            missingJ = (int)(rng.uniformRv() * data.cols());
            cnt++;
            if(cnt > 10000)
                Msg::error("nimp is too high: every taxon needs at least two specimens, and each trait must stay observed in at least one specimen of every taxon");
        } while (canBeMissing(missingI, missingJ) == false);

        trueMissingValues.insert({{missingI, missingJ}, data(missingI, missingJ)});
        data(missingI, missingJ) = std::numeric_limits<double>::quiet_NaN();
    }
}

void SimulateData::pairWith(const SimulateData& o){
    trials++;
    sampledEvoVCV = o.sampledEvoVCV;
    sampledOmega = o.sampledOmega;
    trueTipMeans = o.trueTipMeans;
    trueMissingValues = o.trueMissingValues;
    tipNameToIndex = o.tipNameToIndex;
}

void SimulateData::startIncrement(void){
    incrementStart = std::chrono::steady_clock::now();
    incrementRunning = true;
}

void SimulateData::endIncrement(void){
    if(incrementRunning == false){
        Msg::warning("endIncrement() called without a matching startIncrement(); ignoring");
        return;
    }
    auto now = std::chrono::steady_clock::now();
    incrementedElapsed += std::chrono::duration<double>(now - incrementStart).count();
    incrementRunning = false;
}

Eigen::VectorXd SimulateData::postBurninThinned(const Eigen::VectorXd& col) const {
    int n = (int)col.size();
    int discard = (int)(n * rankBurninFraction);
    if(discard >= n)
        Msg::error("postBurninThinned: rankBurninFraction leaves no post-burn-in samples");

    std::vector<double> kept;
    kept.reserve((n - discard) / rankThinStride + 1);
    for(int i = discard; i < n; i += rankThinStride)
        kept.push_back(col(i));

    Eigen::VectorXd out(kept.size());
    for(size_t i = 0; i < kept.size(); i++)
        out(i) = kept[i];
    return out;
}

Eigen::VectorXd SimulateData::vcvTraceTrace(const Eigen::MatrixXd& rDat, const std::vector<std::string>& cn,
                                              const std::string& vcvPrefix, int nTraits) const {
    Eigen::VectorXd result;
    for(int i = 0; i < nTraits; i++){
        std::string colName = vcvPrefix + "_(" + std::to_string(i) + "," + std::to_string(i) + ")";
        auto it = std::find(cn.begin(), cn.end(), colName);
        if(it == cn.end())
            Msg::error("vcvTraceTrace: could not find diagonal column " + colName);
        int colIdx = (int)std::distance(cn.begin(), it);
        Eigen::VectorXd trimmed = postBurninThinned(rDat.col(colIdx));
        if(i == 0) result = trimmed;
        else       result += trimmed;
    }
    return result;
}

int SimulateData::computeRank(const Eigen::VectorXd& posterior, double trueVal) const {
    int rank = 0;
    for(int l = 0; l < posterior.size(); l++)
        if(posterior(l) < trueVal)
            rank++;
    return rank;
}

void SimulateData::writeRankRow(const std::string& label, int rank, int L){
    double normalizedRank = (double)rank / (double)(L + 1);
    rankOut << trials << "," << label << "," << rank << "," << L << "," << normalizedRank << "\n";
}

void SimulateData::checkRankUniformity(const Eigen::MatrixXd& rDat, const std::vector<std::string>& cn){
    UserSettings& settings = UserSettings::userSettings();

    if(rankFileInitialized == false){
        rankOut.open(settings.getOutputFile() + "rank_uniform_test.csv");
        if(!rankOut.is_open())
            Msg::error("Could not open rank uniformity output file");
        rankOut << "replicate_id,parameter_label,rank,L,normalized_rank\n";
        rankFileInitialized = true;
    }

    Eigen::VectorXd evoTrace = vcvTraceTrace(rDat, cn, "evo_vcv", ntraits);
    double trueTrace = sampledEvoVCV.trace();
    int rank = computeRank(evoTrace, trueTrace);
    writeRankRow("evo_vcv_trace", rank, (int)evoTrace.size());

    auto omegaIt = std::find(cn.begin(), cn.end(), "evo_omega");
    if(omegaIt != cn.end()){
        Eigen::VectorXd omegaPosterior = postBurninThinned(rDat.col((int)std::distance(cn.begin(), omegaIt)));
        writeRankRow("evo_omega", computeRank(omegaPosterior, sampledOmega), (int)omegaPosterior.size());
    }
    
    if(std::find(cn.begin(), cn.end(), "intra_Lambda_(0,0)") != cn.end()){
        Eigen::VectorXd psiTrace = vcvTraceTrace(rDat, cn, "intra_Lambda", ntraits);
        writeRankRow("intra_Lambda_trace", computeRank(psiTrace, truePsi.trace()), (int)psiTrace.size());
    }

    // --- shared intraspecific VCV and its omega ---
    if(sharedVCV == true){
        Eigen::VectorXd intraTrace = vcvTraceTrace(rDat, cn, "intra_vcv", ntraits);
        writeRankRow("intra_vcv_trace", computeRank(intraTrace, trueSharedVCV.trace()), (int)intraTrace.size());

        auto intraOmegaIt = std::find(cn.begin(), cn.end(), "intra_omega");
        if(intraOmegaIt != cn.end()){
            Eigen::VectorXd intraOmega = postBurninThinned(rDat.col((int)std::distance(cn.begin(), intraOmegaIt)));
            writeRankRow("intra_omega", computeRank(intraOmega, trueSharedOmega), (int)intraOmega.size());
        }
    }

    // --- per-taxon intraspecific VCV: rank of TRUE trace among posterior trace draws ---
    for(auto& tipEntry : trueTipVCVs){
        const std::string& tipName = tipEntry.first;
        const Eigen::MatrixXd& trueVCV = tipEntry.second;

        std::string firstCol = tipName + "_vcv_(0,0)";
        if(std::find(cn.begin(), cn.end(), firstCol) == cn.end())
            continue;   // e.g. a singleton-observation tip has no VCV parameter; skip cleanly

        Eigen::VectorXd tipTrace = vcvTraceTrace(rDat, cn, tipName + "_vcv", ntraits);
        double trueTrace = trueVCV.trace();
        int rank = computeRank(tipTrace, trueTrace);
        writeRankRow(tipName + "_vcv_trace", rank, (int)tipTrace.size());
    }

    // --- per-taxon omega_i: rank of the TRUE omega_i among its posterior draws ---
    for(auto& tipEntry : trueTipOmegas){
        auto omegaCol = std::find(cn.begin(), cn.end(), tipEntry.first + "_omega");
        if(omegaCol == cn.end())
            continue;   // singleton-observation tip: no VCV, hence no omega
        Eigen::VectorXd omegaPosterior = postBurninThinned(rDat.col((int)std::distance(cn.begin(), omegaCol)));
        writeRankRow(tipEntry.first + "_omega", computeRank(omegaPosterior, tipEntry.second), (int)omegaPosterior.size());
    }

    // --- per-taxon, per-trait intraspecific mean: rank for EACH component ---
    for(auto& tipEntry : trueTipMeans){
        const std::string& tipName = tipEntry.first;
        const Eigen::VectorXd& trueMean = tipEntry.second;

        std::string firstCol = tipName + "_mean_0";
        if(std::find(cn.begin(), cn.end(), firstCol) == cn.end())
            continue;   // singleton-observation tip: mean is fixed, not sampled

        for(int k = 0; k < ntraits; k++){
            std::string colName = tipName + "_mean_" + std::to_string(k);
            auto it = std::find(cn.begin(), cn.end(), colName);
            if(it == cn.end()){
                Msg::warning("checkRankUniformity: could not find column " + colName + "; skipping");
                continue;
            }
            int colIdx = (int)std::distance(cn.begin(), it);
            Eigen::VectorXd posterior = postBurninThinned(rDat.col(colIdx));
            int rank = computeRank(posterior, trueMean(k));
            writeRankRow(tipName + "_mean_" + std::to_string(k), rank, (int)posterior.size());
        }
    }

    rankOut.flush();
}

void SimulateData::checkCredInt(void){
    UserSettings& settings = UserSettings::userSettings();
    ReadTSV r(settings.getOutputFile() + "_Outfile.tsv", false, true);
    Eigen::MatrixXd rDat = r.getEigenMat();
    std::vector<std::string> cn = r.getColnames();
    
    if(settings.getRankUniformTesting() == true)
        checkRankUniformity(rDat, cn);
    
    // Evaluate evolutionary VCV coverage
    int evoVCVCovered = 0;
    for(int x = 0; x < cn.size(); x++){
        std::string s = cn[x];
        if(s.substr(0, 7) == "evo_vcv"){
            size_t rowPos = s.find_first_of("0123456789");
            size_t commaPos = s.find(',');
            int i = std::stoi(s.substr(rowPos, commaPos - rowPos));
            int j = std::stoi(s.substr(commaPos + 1));
            auto impInterval = Utility::Bayesian::credibleIntervalBurnIn(rDat.col(x), 0.5);
            if(sampledEvoVCV(i,j) < impInterval.second && sampledEvoVCV(i,j) > impInterval.first){
                vcvInCredInt(i,j)++;
                evoVCVCovered++;
            }
        }
    }
    // Evaluate coverage of omega, the hyper-prior on the scale of the evolutionary VCV
    // (reported separately; it is not part of the total coverage)
    auto omegaIt = std::find(cn.begin(), cn.end(), "evo_omega");
    if(omegaIt != cn.end()){
        auto omegaInterval = Utility::Bayesian::credibleIntervalBurnIn(rDat.col((int)std::distance(cn.begin(), omegaIt)), 0.5);
        if(sampledOmega > omegaInterval.first && sampledOmega < omegaInterval.second)
            omegaInCredInt++;
    }

    // Evaluate coverage of the shared intraspecific VCV and its omega
    int sharedVCVCoveredThisRep = 0;
    if(sharedVCV == true){
        for(int i = 0; i < ntraits; i++){
            for(int j = 0; j < ntraits; j++){
                std::string paramName = "intra_vcv_(" + std::to_string(i) + "," + std::to_string(j) + ")";
                auto it = std::find(cn.begin(), cn.end(), paramName);
                if(it == cn.end())
                    Msg::error("checkCredInt: could not find column " + paramName);
                auto interval = Utility::Bayesian::credibleIntervalBurnIn(rDat.col((int)std::distance(cn.begin(), it)), 0.5);
                if(trueSharedVCV(i,j) < interval.second && trueSharedVCV(i,j) > interval.first){
                    sharedVCVInCredInt(i,j)++;
                    sharedVCVCoveredThisRep++;
                }
            }
        }
        auto intraOmegaIt = std::find(cn.begin(), cn.end(), "intra_omega");
        if(intraOmegaIt != cn.end()){
            auto interval = Utility::Bayesian::credibleIntervalBurnIn(rDat.col((int)std::distance(cn.begin(), intraOmegaIt)), 0.5);
            if(trueSharedOmega > interval.first && trueSharedOmega < interval.second)
                sharedOmegaInCredInt++;
        }
    }

    // Evaluate tip mean coverage
    int tipMeanCoveredThisRep = 0;
    for(auto& tipEntry : trueTipMeans) {
        std::string tipName = tipEntry.first;
        Eigen::VectorXd trueMean = tipEntry.second;
        int tipIdx = tipNameToIndex[tipName];
        int tipMeanCovered = 0;
        
        for(int traitIdx = 0; traitIdx < ntraits; traitIdx++) {
            std::string paramName = tipName + "_mean_" + std::to_string(traitIdx);
            
            auto it = std::find(cn.begin(), cn.end(), paramName);
            if(it != cn.end()) {
                int colIdx = std::distance(cn.begin(), it);
                auto impInterval = Utility::Bayesian::credibleIntervalBurnIn(rDat.col(colIdx), 0.5);
                
                if(trueMean(traitIdx) < impInterval.second && trueMean(traitIdx) > impInterval.first) {
                    tipMeanInCredInt(tipIdx,traitIdx)++;
                    tipMeanCovered++;
                }
            }
        }
        tipMeanCoveredThisRep += tipMeanCovered;
    }
    
    // Evaluate tip VCV coverage
    int tipVCVCoveredThisRep = 0;
    for(auto& tipEntry : trueTipVCVs) {
        std::string tipName = tipEntry.first;
        Eigen::MatrixXd trueVCV = tipEntry.second;
        int tipIdx = tipNameToIndex[tipName];
        int tipVCVCovered = 0;
        
        for(int i = 0; i < ntraits; i++) {
            for(int j = 0; j < ntraits; j++) {
                std::string paramName = tipName + "_vcv_(" + std::to_string(i) + "," + std::to_string(j) + ")";
                
                auto it = std::find(cn.begin(), cn.end(), paramName);
                if(it != cn.end()) {
                    int colIdx = std::distance(cn.begin(), it);
                    auto impInterval = Utility::Bayesian::credibleIntervalBurnIn(rDat.col(colIdx), 0.5);
                    
                    if(trueVCV(i,j) < impInterval.second && trueVCV(i,j) > impInterval.first) {
                        tipVCVInCredInt[tipIdx](i,j)++;
                        tipVCVCovered++;
                    }
                }
            }
        }
        tipVCVCoveredThisRep += tipVCVCovered;
    }

    // Evaluate coverage of omega_i, the hyper-prior on the scale of each tip VCV
    // (reported separately; it is not part of the total coverage)
    for(auto& tipEntry : trueTipOmegas){
        auto omegaCol = std::find(cn.begin(), cn.end(), tipEntry.first + "_omega");
        if(omegaCol == cn.end())
            continue;
        auto omegaInterval = Utility::Bayesian::credibleIntervalBurnIn(rDat.col((int)std::distance(cn.begin(), omegaCol)), 0.5);
        if(tipEntry.second > omegaInterval.first && tipEntry.second < omegaInterval.second)
            tipOmegaInCredInt++;
    }
    
    // Evaluate missing data imputation
    int missingCoveredThisRep = 0;
    for(int x = 0; x < (int)cn.size(); x++){
        std::string s = cn[x];
        if(s.substr(0, 8) == "missing_"){
            size_t parenOpen  = s.find('(');
            size_t parenClose = s.find(')');
            size_t lastUnderscore = s.rfind('_', parenOpen - 1);

            std::string tipName = s.substr(8, lastUnderscore - 8);

            std::string inside = s.substr(parenOpen + 1, parenClose - parenOpen - 1);
            size_t commaPos = inside.find(',');
            int localRow = std::stoi(inside.substr(0, commaPos));
            int col      = std::stoi(inside.substr(commaPos + 1));

            // reconstruct absolute row
            auto tipIt = tipNameToIndex.find(tipName);
            if(tipIt == tipNameToIndex.end()) continue;
            int tipIdx = tipIt->second;
            int absRow = tipIdx * nind + localRow;

            auto it = trueMissingValues.find({absRow, col});
            if(it != trueMissingValues.end()){
                double trueVal = it->second;
                auto impInterval = Utility::Bayesian::credibleIntervalBurnIn(rDat.col(x), 0.5);
                if(trueVal > impInterval.first && trueVal < impInterval.second){
                    int impIdx = (int)std::distance(trueMissingValues.begin(), it);
                    imputedInCredInt(impIdx)++;
                    missingCoveredThisRep++;
                }
            }
        }
    }

    // the intraspecific VCV elements checked in this replicate: one shared matrix, or one per tip
    const int intraCoveredThisRep = (sharedVCV == true) ? sharedVCVCoveredThisRep : tipVCVCoveredThisRep;
    const int intraElements       = fitShared ? 0 : ((sharedVCV == true) ? 1 : ntips) * ntraits * ntraits;

    double evoRateThisRep     = (ntraits > 0) ? (double)evoVCVCovered / (double)(ntraits * ntraits) : std::nan("");
    double tipVCVRateThisRep  = (intraElements > 0) ? (double)intraCoveredThisRep / (double)intraElements : std::nan("");
    double tipMeanRateThisRep = (ntips > 0 && ntraits > 0) ? (double)tipMeanCoveredThisRep / (double)(ntips * ntraits) : std::nan("");

    evoVCVRepCoverage.push_back(evoRateThisRep);
    tipVCVRepCoverage.push_back(tipVCVRateThisRep);
    tipMeanRepCoverage.push_back(tipMeanRateThisRep);

    if(nimp > 0){
        double missingRateThisRep = (double)missingCoveredThisRep / (double)nimp;
        missingRepCoverage.push_back(missingRateThisRep);
    }

    int numThisRep = evoVCVCovered + intraCoveredThisRep + tipMeanCoveredThisRep + missingCoveredThisRep;
    int denThisRep = (ntraits * ntraits) + intraElements + (ntips * ntraits) + nimp;
    
    double totalRateThisRep = (denThisRep > 0) ? (double)numThisRep / (double)denThisRep : std::nan("");
    totalRepCoverage.push_back(totalRateThisRep);
}

std::pair<double,double> SimulateData::meanAndSE(const std::vector<double>& v) const {
    std::vector<double> clean;
    clean.reserve(v.size());
    for(double x : v)
        if(!std::isnan(x))
            clean.push_back(x);

    if(clean.empty())
        return std::make_pair(std::nan(""), std::nan(""));

    double sum = 0.0;
    for(double x : clean)
        sum += x;
    double mean = sum / (double)clean.size();

    if(clean.size() < 2)
        return std::make_pair(mean, std::nan(""));

    double ss = 0.0;
    for(double x : clean)
        ss += (x - mean) * (x - mean);
    double sd = std::sqrt(ss / (double)(clean.size() - 1));
    double se = sd / std::sqrt((double)clean.size());
    
    return std::make_pair(mean, se);
}

void SimulateData::print(void){
    int total = 0;
    for(auto& m : tipVCVInCredInt)
        total += m.sum();

    // the intraspecific VCV rows: one shared matrix, or one per tip
    const bool shared      = (sharedVCV == true);
    const int  intraCovered = shared ? sharedVCVInCredInt.sum() : total;
    const int  intraTotal   = fitShared ? 0 : trials * (shared ? 1 : ntips) * ntraits * ntraits;
    const int  omegaCovered = shared ? sharedOmegaInCredInt : tipOmegaInCredInt;
    const int  omegaTotal   = shared ? trials : trials * ntips;
    std::string intraLabel  = shared ? "Shared VCV coverage:" : "Tip VCV coverage:";
    std::string omegaLabel  = shared ? "Shared VCV scale (omega_w):" : "Tip VCV scale (omega_i):";
    intraLabel.resize(38, ' ');
    omegaLabel.resize(38, ' ');

    std::pair<double,double> evoStats     = meanAndSE(evoVCVRepCoverage);
    std::pair<double,double> tipVCVStats  = meanAndSE(tipVCVRepCoverage);
    std::pair<double,double> tipMeanStats = meanAndSE(tipMeanRepCoverage);
    std::pair<double,double> missingStats = meanAndSE(missingRepCoverage);
    std::pair<double,double> totalStats   = meanAndSE(totalRepCoverage);

    std::cout << "-----------------------------------------------------------------------" << std::endl;
    std::cout << "Pooled coverage (all element x replicate checks)" << std::endl;
    std::cout << "-----------------------------------------------------------------------" << std::endl;
    std::cout << "Evolutionary VCV coverage:            " << vcvInCredInt.sum() << "/" << (trials * ntraits * ntraits) << "\t\t | (" << (double)vcvInCredInt.sum() / (trials * ntraits * ntraits) << ")" << "\n";
    std::cout << "Evolutionary VCV scale (omega):       " << omegaInCredInt << "/" << trials << "\t\t | (" << (double)omegaInCredInt / trials << ")" << "\n";
    if(fitShared == false){
        std::cout << intraLabel << intraCovered << "/" << intraTotal << "\t\t | (" << (double)intraCovered / intraTotal << ")" << "\n";
        std::cout << omegaLabel << omegaCovered << "/" << omegaTotal << "\t\t | (" << (double)omegaCovered / omegaTotal << ")" << "\n";
    }
    std::cout << "Tip mean coverage:                    " << tipMeanInCredInt.sum() << "/" << (trials * ntips * ntraits) << "\t\t | (" << (double)tipMeanInCredInt.sum() / (trials * ntips * ntraits) << ")" << "\n";
    std::cout << "Missing data coverage:                " << imputedInCredInt.sum() << "/" << (trials * nimp) << "\t\t | (" << (double)imputedInCredInt.sum() / (trials * nimp) << ")" << "\n";
    std::cout << "-----------------------------------------------------------------------" << std::endl;
    std::cout << "Per-replicate coverage (mean +/- SE across " << trials << " replicates, SE = SD/sqrt(n reps));" << std::endl;
    std::cout << "-----------------------------------------------------------------------" << std::endl;
    std::cout << "Total coverage:                       " << totalStats.first << " +/- " << totalStats.second << "\n";
    std::cout << "Evolutionary VCV coverage:            " << evoStats.first << " +/- " << evoStats.second << "\n";
    if(fitShared == false)
        std::cout << intraLabel << tipVCVStats.first << " +/- " << tipVCVStats.second << "\n";
    std::cout << "Tip mean coverage:                    " << tipMeanStats.first << " +/- " << tipMeanStats.second << "\n";
    std::cout << "Missing data coverage:                " << missingStats.first << " +/- " << missingStats.second << "\n";
    std::cout << "-----------------------------------------------------------------------" << std::endl;
}

void SimulateData::writeCoverage(void){
    UserSettings& settings = UserSettings::userSettings();
    std::string logFile = settings.getOutputFile() + "CoverageResults.txt";
    
    std::ofstream log(logFile);
    if (!log.is_open())
        Msg::error("Could not open log file: " + logFile);
        
    int total = 0;
    for(auto& m : tipVCVInCredInt)
        total += m.sum();

    // the intraspecific VCV rows: one shared matrix, or one per tip
    const bool shared      = (sharedVCV == true);
    const int  intraCovered = shared ? sharedVCVInCredInt.sum() : total;
    const int  intraTotal   = fitShared ? 0 : trials * (shared ? 1 : ntips) * ntraits * ntraits;
    const int  omegaCovered = shared ? sharedOmegaInCredInt : tipOmegaInCredInt;
    const int  omegaTotal   = shared ? trials : trials * ntips;
    std::string intraLabel  = shared ? "Shared VCV coverage:" : "Tip VCV coverage:";
    std::string omegaLabel  = shared ? "Shared VCV scale (omega_w):" : "Tip VCV scale (omega_i):";
    intraLabel.resize(38, ' ');
    omegaLabel.resize(38, ' ');
    const int totalDen = (trials * ntraits * ntraits) + intraTotal + (trials * ntips * ntraits) + (trials * nimp);

    int cumCov = intraCovered;
    cumCov += vcvInCredInt.sum();
    cumCov += tipMeanInCredInt.sum();
    cumCov += imputedInCredInt.sum();

    log << "Total coverage: " << cumCov << "/" << totalDen << " | ("<< (double) cumCov / totalDen << ")\n";
    
    log << "-----------------------------------------------------------------------\n";
    log << "Evolutionary VCV coverage:            " << vcvInCredInt.sum() << "/" << (trials * ntraits * ntraits) << " | (" << (double)vcvInCredInt.sum() / (trials * ntraits * ntraits) << ")" << "\n";
    log << "Evolutionary VCV scale (omega):       " << omegaInCredInt << "/" << trials << " | (" << (double)omegaInCredInt / trials << ")" << "\n";
    if(fitShared == false){
        log << intraLabel << intraCovered << "/" << intraTotal << " | (" << (double)intraCovered / intraTotal << ")" << "\n";
        log << omegaLabel << omegaCovered << "/" << omegaTotal << " | (" << (double)omegaCovered / omegaTotal << ")" << "\n";
    }
    log << "Tip mean coverage:                    " <<  tipMeanInCredInt.sum() << "/" << (trials * ntips * ntraits) << " | (" << (double)tipMeanInCredInt.sum() / (trials * ntips * ntraits) << ")" << "\n";
    log << "Missing data coverage:                " <<  imputedInCredInt.sum() << "/" << (trials * nimp) << " | (" << (double)imputedInCredInt.sum() / (trials * nimp) << ")" << "\n";

    std::pair<double,double> evoStats     = meanAndSE(evoVCVRepCoverage);
    std::pair<double,double> tipVCVStats  = meanAndSE(tipVCVRepCoverage);
    std::pair<double,double> tipMeanStats = meanAndSE(tipMeanRepCoverage);
    std::pair<double,double> missingStats = meanAndSE(missingRepCoverage);
    std::pair<double,double> totalStats   = meanAndSE(totalRepCoverage);

    log << "-----------------------------------------------------------------------\n";
    log << "Per-replicate coverage (mean +/- SE across " << trials << " replicates; SE = SD/sqrt(n reps))\n";
    log << "-----------------------------------------------------------------------\n";
    log << "Total coverage: " << totalStats.first << " +/- " << totalStats.second << "\n";
    log << "-----------------------------------------------------------------------\n";
    log << "Evolutionary VCV coverage:            " << evoStats.first << " +/- " << evoStats.second << "\n";
    if(fitShared == false)
        log << intraLabel << tipVCVStats.first << " +/- " << tipVCVStats.second << "\n";
    log << "Tip mean coverage:                    " << tipMeanStats.first << " +/- " << tipMeanStats.second << "\n";
    log << "Missing data coverage:                " << missingStats.first << " +/- " << missingStats.second << "\n";

    log.close();
    
    if(rankFileInitialized)
        rankOut.close();
}
