#include "MarginalLikelihood.hpp"
#include "Models/PocketModels/BURLPocket.hpp"
#include "Models/PocketModels/BURLPocketShared.hpp"
#include "Utils/Msg.hpp"
#include "Utils/Probability.hpp"
#include "Utils/ReadTSV.hpp"
#include "Utils/UserSettings.hpp"

#include <algorithm>
#include <map>
#include <string>

MarginalLikelihood::MarginalLikelihood(Tree* backbone, const std::vector<std::string>& datRN, Eigen::MatrixXd* dat):
    pocketModel(nullptr),
    numCycles(100000){
    UserSettings& settings = UserSettings::userSettings();
    sharedIntraspecific = settings.getSharedVCV();
    readOrdinates();
    
    if(sharedIntraspecific == true)
        pocketModel = new BURLPocketShared(backbone, datRN, dat);
    else
        pocketModel = new BURLPocket(backbone, datRN, dat);
}

MarginalLikelihood::~MarginalLikelihood(void){
    delete pocketModel;
}

void MarginalLikelihood::setNumCycles(int n){
    if(n < 10)
        Msg::error("the reduced runs need at least 10 cycles");
    numCycles = n;
}

double MarginalLikelihood::run(void){
    double lnpost = 0.0;
    double lnl = 0.0;
    double lnp = 0.0;
    
    //Procedure:
    // first: \Sigma_evo | D (estimated via trace file);
    // then: \Sigma_intra | \Sigma_evo, D (estimated via reduced run); omegas fall out
    
    int evoIdx = (int)(std::find(ordinateLabels.begin(), ordinateLabels.end(), "evo") - ordinateLabels.begin());
    if(evoIdx == (int)ordinateLabels.size())
        Msg::error("No evolutionary VCV (\"evo\") in " + tracerFileName);
    if((int)traceTipLabels.size() != pocketModel->getNumUpdatableTips())
        Msg::error("The trace in " + tracerFileName + " has means for " + std::to_string(traceTipLabels.size()) +
                   " taxa but the data have " + std::to_string(pocketModel->getNumUpdatableTips()) + " with more than one observation");
    
    pocketModel->reset();
    pocketModel->setEvolVCV(ordinateMatrices[evoIdx]);
    for(int g = 0; g < numTraceSamples; g++){
        for(size_t t = 0; t < traceTipLabels.size(); t++)
            pocketModel->setTipMean(traceTipLabels[t], traceTipMeans[t][g]);
        pocketModel->setEvolOmega(traceOmegas[evoIdx][g]);
        pocketModel->accummulateConditionalProbability();
    }
    lnpost = pocketModel->getConditionalProbability(0.0);
    
    //add omega posterior contribution: omega_evo | Sigma_evo* is a direct Gamma density
    const double gammaAlpha = 1 + pocketModel->getDof() * pocketModel->getNumTraits() * 0.5;
    lnpost += Probability::Gamma::lnPdf(gammaAlpha, 1 + ordinateMatrices[evoIdx].inverse().trace() * 0.5, ordinateOmegas[evoIdx]);
    
    pocketModel->reset();
    pocketModel->setEvolVCV(ordinateMatrices[evoIdx]);
    pocketModel->setEvolOmega(ordinateOmegas[evoIdx]);

    if(hasHyperColumns == false)
        Msg::error("No intraspecific hyper-parameter columns (intra_psi_(i,j), intra_omega_shape) in " + tracerFileName);
    const double hyperShape = pocketModel->snapOmegaShape(hyperShapeStar);
    pocketModel->clearConditionals();
    pocketModel->setTargetHyper(hyperPsiStar, hyperShape);
    for(int cyc = 0; cyc < numCycles; cyc++)
        pocketModel->cycle();
    lnpost += pocketModel->getConditionalProbability(burnInFraction);
    pocketModel->setOmegaHyper(hyperPsiStar, hyperShape);

    for(size_t i = 0; i < ordinateMatrices.size(); i++){
        if((int)i == evoIdx)
            continue;
        pocketModel->clearConditionals();
        pocketModel->setTargetTip(ordinateMatrices[i], ordinateLabels[i]);

        for(int cyc = 0; cyc < numCycles; cyc++){
            pocketModel->cycle();
        }
        
        lnpost += pocketModel->getConditionalProbability(burnInFraction);
        lnpost += Probability::Gamma::lnPdf(hyperShape + 0.5 * pocketModel->getDof() * pocketModel->getNumTraits(), hyperShape + (hyperPsiStar * ordinateMatrices[i].inverse()).trace() * 0.5, ordinateOmegas[i]);
        pocketModel->setTipVCV(ordinateMatrices[i], ordinateOmegas[i], ordinateLabels[i]);   // pin it for the blocks that follow
    }
    
    lnl = pocketModel->lnIntegratedLikelihood();
    lnp = pocketModel->lnPriorAtPins();
    
    return lnl + lnp - lnpost;
}

void MarginalLikelihood::readOrdinates(void){
    UserSettings& settings = UserSettings::userSettings();
    tracerFileName = settings.getOutputFile() + "_Outfile.tsv";

    ordinateLabels.clear();
    ordinateMatrices.clear();
    ordinateOmegas.clear();
    traceMatrices.clear();
    traceOmegas.clear();
    traceTipLabels.clear();
    traceTipMeans.clear();
    hasHyperColumns = false;

    ReadTSV r = ReadTSV(tracerFileName, false, true);
    const std::vector<std::string> colnames = r.getColnames();
    const std::vector<std::vector<double>> rows = r.getReadData();

    // Group the trace columns by label: "<label>_vcv_(i,j)" and "<label>_omega" for the variance blocks,
    // "<taxon>_mean_k" for the tip means.
    struct Entry { int i; int j; int col; };
    struct Block { std::string label; std::vector<Entry> entries; int omegaCol = -1; int dim = 0; };
    struct TipMean { std::string label; std::vector<int> cols; };      // cols[k] = column of trait k
    std::vector<Entry> psiEntries;
    int psiDim = 0;
    std::vector<Block> blocks;
    std::vector<TipMean> tipMeans;
    std::map<std::string, int> blockIndex, tipMeanIndex;

    auto blockFor = [&](const std::string& label) -> Block& {
        auto it = blockIndex.find(label);
        if(it == blockIndex.end()){
            blockIndex[label] = (int)blocks.size();
            blocks.push_back(Block());
            blocks.back().label = label;
            return blocks.back();
        }
        return blocks[it->second];
    };

    const std::string vcvTag = "_vcv_(";
    const std::string omegaTag = "_omega";
    const std::string meanTag = "_mean_";
    const std::string psiTag = "intra_psi_(";
    for(int c = 0; c < (int)colnames.size(); c++){
        const std::string& s = colnames[c];
        size_t pos = s.find(vcvTag);
        size_t meanPos = s.rfind(meanTag);
        if(s.rfind(psiTag, 0) == 0){
            const std::string rest = s.substr(psiTag.size());
            const size_t comma = rest.find(',');
            if(comma == std::string::npos)
                Msg::error("Cannot parse trace column \"" + s + "\"");
            const int i = std::stoi(rest.substr(0, comma));
            const int j = std::stoi(rest.substr(comma + 1));
            psiEntries.push_back({i, j, c});
            psiDim = std::max(psiDim, std::max(i, j) + 1);
        }else if(pos != std::string::npos){
            std::string rest = s.substr(pos + vcvTag.size());      // "i,j)"
            size_t comma = rest.find(',');
            if(comma == std::string::npos)
                Msg::error("Cannot parse trace column \"" + s + "\"");
            Block& b = blockFor(s.substr(0, pos));
            int i = std::stoi(rest.substr(0, comma));
            int j = std::stoi(rest.substr(comma + 1));
            b.entries.push_back({i, j, c});
            b.dim = std::max(b.dim, std::max(i, j) + 1);
        }else if(s.size() > omegaTag.size() && s.compare(s.size() - omegaTag.size(), omegaTag.size(), omegaTag) == 0){
            blockFor(s.substr(0, s.size() - omegaTag.size())).omegaCol = c;
        }else if(meanPos != std::string::npos && meanPos > 0 && meanPos + meanTag.size() < s.size()){
            const std::string label = s.substr(0, meanPos);
            const int k = std::stoi(s.substr(meanPos + meanTag.size()));
            auto it = tipMeanIndex.find(label);
            if(it == tipMeanIndex.end()){
                tipMeanIndex[label] = (int)tipMeans.size();
                tipMeans.push_back(TipMean());
                tipMeans.back().label = label;
                it = tipMeanIndex.find(label);
            }
            TipMean& tm = tipMeans[it->second];
            if((int)tm.cols.size() <= k)
                tm.cols.resize(k + 1, -1);
            tm.cols[k] = c;
        }
    }

    if(blocks.empty())
        Msg::error("No variance-covariance columns found in " + tracerFileName);

    const int numRows = (int)rows.size();
    const int firstRow = (int)(burnInFraction * numRows);
    numTraceSamples = numRows - firstRow;
    if(numTraceSamples < 1)
        Msg::error("The trace in " + tracerFileName + " has no samples after burn-in");

    for(const Block& b : blocks){
        if(b.omegaCol < 0)
            Msg::error("No omega column found for \"" + b.label + "\" in " + tracerFileName);
        if((int)b.entries.size() != b.dim * b.dim)
            Msg::error("Incomplete VCV columns for \"" + b.label + "\" in " + tracerFileName);

        std::vector<Eigen::MatrixXd> samples;
        std::vector<double> omegas;
        samples.reserve(numTraceSamples);
        omegas.reserve(numTraceSamples);
        Eigen::MatrixXd sum = Eigen::MatrixXd::Zero(b.dim, b.dim);
        double omegaSum = 0.0;
        for(int k = firstRow; k < numRows; k++){
            Eigen::MatrixXd m(b.dim, b.dim);
            for(const Entry& e : b.entries)
                m(e.i, e.j) = rows[k][e.col];
            sum += m;
            omegaSum += rows[k][b.omegaCol];
            samples.push_back(m);
            omegas.push_back(rows[k][b.omegaCol]);
        }
        const double count = (double)numTraceSamples;

        ordinateLabels.push_back(b.label);
        ordinateMatrices.push_back(sum / count);
        ordinateOmegas.push_back(omegaSum / count);
        traceMatrices.push_back(std::move(samples));
        traceOmegas.push_back(std::move(omegas));
    }

    int hyperShapeCol = -1;
    for(int c = 0; c < (int)colnames.size(); c++)
        if(colnames[c] == "intra_omega_shape")
            hyperShapeCol = c;
    if(hyperShapeCol >= 0 && psiDim > 0 && (int)psiEntries.size() == psiDim * psiDim){
        std::vector<double> shapes;
        hyperPsiStar = Eigen::MatrixXd::Zero(psiDim, psiDim);
        for(int k = firstRow; k < numRows; k++){
            for(const Entry& e : psiEntries)
                hyperPsiStar(e.i, e.j) += rows[k][e.col];
            shapes.push_back(rows[k][hyperShapeCol]);
        }
        std::sort(shapes.begin(), shapes.end());
        hyperPsiStar   /= (double)numTraceSamples;
        hyperShapeStar = shapes[shapes.size() / 2];
        hasHyperColumns = true;
    }

    for(const TipMean& tm : tipMeans){
        for(int c : tm.cols)
            if(c < 0)
                Msg::error("Incomplete mean columns for \"" + tm.label + "\" in " + tracerFileName);
        std::vector<Eigen::VectorXd> samples;
        samples.reserve(numTraceSamples);
        for(int k = firstRow; k < numRows; k++){
            Eigen::VectorXd mu((int)tm.cols.size());
            for(int i = 0; i < (int)tm.cols.size(); i++)
                mu(i) = rows[k][tm.cols[i]];
            samples.push_back(mu);
        }
        traceTipLabels.push_back(tm.label);
        traceTipMeans.push_back(std::move(samples));
    }
}
