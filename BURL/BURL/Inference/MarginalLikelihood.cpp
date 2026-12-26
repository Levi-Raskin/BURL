#include "MarginalLikelihood.hpp"
#include "Models/PocketModels/BURLPocket.hpp"
#include "Utils/Msg.hpp"
#include "Utils/ReadTSV.hpp"
#include "Utils/UserSettings.hpp"

#include <algorithm>
#include <map>
#include <string>

MarginalLikelihood::MarginalLikelihood(Tree* backbone, const std::vector<std::string>& datRN, Eigen::MatrixXd* dat) :
    pocketModel(nullptr),
    lnMarginalLikelihood(0.0){
    UserSettings& settings = UserSettings::userSettings();
    sharedIntraspecific = settings.getSharedVCV();
    readOrdinates();
    
    pocketModel = new BURLPocket(backbone, datRN, dat);
}

MarginalLikelihood::~MarginalLikelihood(void){
    delete pocketModel;
}

double MarginalLikelihood::run(void){
    //Procedure:
    // first: \Sigma_evo | D (estimated via trace file);
    // then: \Sigma_intra | \Sigma_evo, D (estimated via reduced run); omegas fall out
    
    
    
    return lnMarginalLikelihood;
}

void MarginalLikelihood::readOrdinates(void){
    UserSettings& settings = UserSettings::userSettings();
    tracerFileName = settings.getOutputFile() + "_Outfile.tsv";
    const double burnInFraction = 0.1;

    ordinateLabels.clear();
    ordinateMatrices.clear();
    ordinateOmegas.clear();

    ReadTSV r = ReadTSV(tracerFileName, false, true);
    const std::vector<std::string> colnames = r.getColnames();
    const std::vector<std::vector<double>> rows = r.getReadData();

    // Group the trace columns by label: "<label>_vcv_(i,j)" and "<label>_omega".
    struct Entry { int i; int j; int col; };
    struct Block { std::string label; std::vector<Entry> entries; int omegaCol = -1; int dim = 0; };
    std::vector<Block> blocks;
    std::map<std::string, int> blockIndex;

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
    for(int c = 0; c < (int)colnames.size(); c++){
        const std::string& s = colnames[c];
        size_t pos = s.find(vcvTag);
        if(pos != std::string::npos){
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
        }
    }

    if(blocks.empty())
        Msg::error("No variance-covariance columns found in " + tracerFileName);

    const int numRows = (int)rows.size();
    const int firstRow = (int)(burnInFraction * numRows);
    if(numRows - firstRow < 1)
        Msg::error("The trace in " + tracerFileName + " has no samples after burn-in");

    for(const Block& b : blocks){
        if(b.omegaCol < 0)
            Msg::error("No omega column found for \"" + b.label + "\" in " + tracerFileName);
        if((int)b.entries.size() != b.dim * b.dim)
            Msg::error("Incomplete VCV columns for \"" + b.label + "\" in " + tracerFileName);

        Eigen::MatrixXd sum = Eigen::MatrixXd::Zero(b.dim, b.dim);
        double omegaSum = 0.0;
        for(int k = firstRow; k < numRows; k++){
            for(const Entry& e : b.entries)
                sum(e.i, e.j) += rows[k][e.col];
            omegaSum += rows[k][b.omegaCol];
        }
        const double count = (double)(numRows - firstRow);

        ordinateLabels.push_back(b.label);
        ordinateMatrices.push_back(sum / count);
        ordinateOmegas.push_back(omegaSum / count);
    }
}
