#include "Inference/MarginalLikelihood.hpp"
#include "Models/BURL.hpp"
#include "Models/BURLSharedVCV.hpp"
#include "Mcmc.hpp"
#include "Msg.hpp"
#include "MetropolisCoupledMcmc.hpp"
#include "Node.hpp"
#include "ReadTSV.hpp"
#include "ReadCSV.hpp"
#include "SimulateData.hpp"
#include "Tree.hpp"
#include "UserSettings.hpp"
#include "Utility.hpp"
#include "IntraspecificHyperParameter.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>


void checkInputs(Tree& tree, const std::vector<std::string>& names, const std::vector<int>& lines, const Eigen::MatrixXd& dat);
void printHeader(void);
std::string formatDuration(double seconds);

int main(int argc, const char* argv[]) {
    printHeader();
    UserSettings& settings = UserSettings::userSettings();
    settings.initializeSettings(argc, argv);
    settings.print();
    std::string readDatType = settings.getReadDataType();
    settings.writeLog();
    
    if(settings.getCoverageCheck() == true){
            int numChains = settings.getNumChains();
            unsigned long numCycles = settings.getChainLength();
            int pf = settings.getPrintFrequency();
            int sf = settings.getSampleFrequency();
            
            int numReps = settings.getNumReps();
            
            SimulateData s = SimulateData();
            SimulateData sharedFit(true);
            const bool simulateShared = settings.getSharedVCV() && settings.getRankUniformTesting();
            const bool paired = settings.getSharedVCV() && !settings.getRankUniformTesting();
            const std::string stem = settings.getOutputFile();

            auto fit = [&](SimulateData& scorer, bool shared){
                if(numChains > 1){
                    std::vector<Model*> perikymataModels;
                    perikymataModels.resize(numChains);
                    for(int c = 0; c < numChains; c++){
                        if(shared == false)
                            perikymataModels[c] = new BURL(s.getSimulatedTree(), s.getSimulatedRownames(), s.getSimulatedData());
                        else
                            perikymataModels[c] = new BURLSharedVCV(s.getSimulatedTree(), s.getSimulatedRownames(), s.getSimulatedData());
                    }

                    MetropolisCoupledMcmc mcmc(numCycles, pf, sf, perikymataModels);
                    scorer.startIncrement();
                    mcmc.run();
                    scorer.endIncrement();
                } else if (numChains == 1){
                    Model* perikymataModel = nullptr;

                    if(shared == false)
                        perikymataModel = new BURL(s.getSimulatedTree(), s.getSimulatedRownames(), s.getSimulatedData());
                    else
                        perikymataModel = new BURLSharedVCV(s.getSimulatedTree(), s.getSimulatedRownames(), s.getSimulatedData());

                    Mcmc mcmc(numCycles, pf, sf, perikymataModel);
                    scorer.startIncrement();
                    mcmc.run();
                    scorer.endIncrement();
                    delete perikymataModel;
                }
            };

            //--------------------------//

            for(int i = 0; i < numReps; i++){
                std::cout << "-----------------------------------------------------------------------" << std::endl;
                std::cout << "On rep " << i + 1 << " of " << numReps << "\n";

                if (i > 0) {
                    double elapsed = s.getIncrementedElapsed();     // MCMC-only cumulative time
                    double avgPerRep = elapsed / i;
                    double eta = avgPerRep * (numReps - i);
                    std::cout << "MCMC elapsed: " << formatDuration(elapsed)
                              << "  |  Avg/rep: " << formatDuration(avgPerRep)
                              << "  |  ETA: " << formatDuration(eta) << "\n";
                }

                std::cout << "-----------------------------------------------------------------------" << std::endl;
                
                // Simulate data
                s.simulateData();
                
                fit(s, simulateShared);
                s.checkCredInt();
                s.print();

                if(paired){
                    settings.setOutputFile(stem + "shared_");
                    sharedFit.pairWith(s);
                    fit(sharedFit, true);
                    sharedFit.checkCredInt();
                    std::cout << "Shared intraspecific VCV model fitted to the same data set" << std::endl;
                    sharedFit.print();
                    settings.setOutputFile(stem);
                }
            }

            {
                std::cout << "-----------------------------------------------------------------------" << std::endl;
                std::cout << "All " << numReps << " reps completed | MCMC time: "
                          << formatDuration(s.getIncrementedElapsed()) << std::endl;
                if(paired)
                    std::cout << "Shared intraspecific VCV model MCMC time: " << formatDuration(sharedFit.getIncrementedElapsed()) << std::endl;
                std::cout << "-----------------------------------------------------------------------" << std::endl;
            }
            
            if(paired){
                settings.setOutputFile(stem + "shared_");
                sharedFit.writeCoverage();
                settings.setOutputFile(stem);
            }
            s.writeCoverage();
            settings.endTiming(formatDuration(s.getIncrementedElapsed()));

        return 0;
    }else{
        
        //read in raw data
        std::vector<std::string> rawReadDatNames;
        std::vector<std::string> readColNames;
        std::vector<int> readLines;
        Eigen::MatrixXd readDat;
        if(readDatType == "csv" || readDatType == "CSV"){
            ReadCSV r = ReadCSV(settings.getInputFile(), true, true);
            rawReadDatNames = r.getRownames();
            readColNames = r.getColnames();
            readLines = r.getLineNumbers();
            readDat = r.getEigenMat();
            
        }else if (readDatType == "tsv"|| readDatType == "TSV"){
            ReadTSV r = ReadTSV(settings.getInputFile(), true, true);
            rawReadDatNames = r.getRownames();
            readColNames = r.getColnames();
            readLines = r.getLineNumbers();
            readDat = r.getEigenMat();
        }else{
            Msg::error("The data file \"" + settings.getInputFile() + "\" must end in .csv (comma-separated) or .tsv (tab-separated)");
        }
        settings.setTraitNames(std::vector<std::string>(readColNames.begin() + 1, readColNames.end()));
        
        //remove quotation marks if we have them
        for(int i = 0 ; i < rawReadDatNames.size(); i++){
            std::string trimmed_name = rawReadDatNames[i];
            trimmed_name.erase(0, trimmed_name.find_first_not_of('"'));
            trimmed_name.erase(trimmed_name.find_last_not_of('"') + 1);
            rawReadDatNames[i] =trimmed_name;
        }

        //read in tree file
        Tree tree = Tree(Tree::readNewickFile(settings.getInputTree()));
        tree.checkBifurcating();
        checkInputs(tree, rawReadDatNames, readLines, readDat);
        
        
        settings.startTiming();
        int numChains = settings.getNumChains();
        int numCycles = settings.getChainLength();
        int pf = settings.getPrintFrequency();
        int sf = settings.getSampleFrequency();
        if(numChains > 1){
            Msg::error("Metropolis coupling is not supported");
//            std::cout << "Running Metropolis-coupled MCMC with " << numChains << " chains parallelized across " << settings.getNumThreads() << " threads \n";
//            std::cout << "-----------------------------------------------------------------------" << std::endl;
//            std::vector<Model*> chains;
//            chains.resize(numChains);
//            for(int i = 0; i < numChains; i++)
//                chains[i] = new BURL(&tree, rawReadDatNames, &readDat);
//
//            MetropolisCoupledMcmc mcmc(numCycles, pf, sf, chains);
//            mcmc.run();
        }else if (numChains == 1){
            std::cout << "Running standard MCMC \n";
            std::cout << "-----------------------------------------------------------------------" << std::endl;
            Model* model = nullptr;
            
            if(settings.getSharedVCV() == false)
                model = new BURL(&tree, rawReadDatNames, &readDat);
            else
                model = new BURLSharedVCV(&tree, rawReadDatNames, &readDat);
                
            const IntraspecificHyperParameter* hyper = static_cast<BURL*>(model)->getOmegaHyper();
            settings.appendLog("Priors");
            settings.appendLog(UserSettings::logLine("  Evolutionary VCV", "Inverse-Wishart(scale = omega_evo * I, df = p + 2), p = number of traits; omega_evo ~ Gamma(shape 1, rate 1)"));
            settings.appendLog(UserSettings::logLine("  Intraspecific VCV", std::string(settings.getSharedVCV() ? "one VCV shared by all taxa: " : "one per taxon: ") + "Inverse-Wishart(scale = omega * Lambda0, df = p + 2); omega ~ Gamma(shape a, rate a)"));
            settings.appendLog(UserSettings::logLine("  Lambda0", "Wishart(df = p + 2, scale = s / (p + 2) * I); s = pooled within-taxon variance = " + std::to_string(hyper->getPriorScale())));
            settings.appendLog(UserSettings::logLine("  a", "uniform over 48 log-spaced values from 0.25 to 50"));
            settings.appendLog(UserSettings::logLine("  Branch lengths", "fixed at the values in the tree file"));
            Mcmc mcmc(numCycles, pf, sf, model);
            mcmc.run();
            std::cout << "-----------------------------------------------------------------------" << std::endl;
            std::cout << "MCMC finished. Samples: " << settings.getTraceFile() << "  Log: " << settings.getLogFile() << std::endl;
        }
        settings.endTiming();
        
        if (settings.getMarginalLikelihood() == true) {
            MarginalLikelihood estimator = MarginalLikelihood(&tree, rawReadDatNames, &readDat);
            const double lnML = estimator.run();
            const double se = estimator.getStdError();
            std::cout << "-----------------------------------------------------------------------" << std::endl;
            std::cout << "log marginal likelihood (Chib's method): " << std::fixed << std::setprecision(2) << lnML << std::endl;
            if(std::isnan(se))
                std::cout << "Monte Carlo standard error: not available (too few samples; run a longer chain)" << std::endl;
            else
                std::cout << "Monte Carlo standard error (approximate, batch means): " << se << std::endl;
            settings.appendMarginalLikelihoodLog(lnML, se);
        }
        
        return 0;
    }
}

namespace {
    std::string joinNames(const std::vector<std::string>& v){
        std::string out;
        for(size_t i = 0; i < v.size() && i < 10; i++)
            out += (i > 0 ? ", " : "") + v[i];
        if(v.size() > 10)
            out += ", ... (" + std::to_string(v.size() - 10) + " more)";
        return out;
    }
}

//Everything that can be wrong with the user's files is found here, before any sampling starts
void checkInputs(Tree& tree, const std::vector<std::string>& names, const std::vector<int>& lines, const Eigen::MatrixXd& dat){
    UserSettings& settings = UserSettings::userSettings();
    auto lineOf = [&](int row){ return (row < (int)lines.size()) ? lines[row] : row + 2; };

    std::vector<std::string> treeTips;
    for(Node* n : tree.getDownPassSequence())
        if(n->getIsTip())
            treeTips.push_back(n->getName());
    std::set<std::string> treeSet(treeTips.begin(), treeTips.end());
    std::map<std::string, std::vector<int>> rowsByTaxon;
    for(int i = 0; i < (int)names.size(); i++)
        rowsByTaxon[names[i]].push_back(i);

    //names must match between the files
    std::vector<std::string> dataOnly, treeOnly;
    for(const auto& kv : rowsByTaxon)
        if(treeSet.count(kv.first) == 0)
            dataOnly.push_back(kv.first);
    for(const std::string& t : treeTips)
        if(rowsByTaxon.count(t) == 0)
            treeOnly.push_back(t);
    if(dataOnly.empty() == false){
        std::string msg = std::to_string(dataOnly.size()) + " of the " + std::to_string(rowsByTaxon.size()) + " taxa in the data file are not in the tree: " + joinNames(dataOnly) + ". ";
        int swapFixes = 0;
        for(std::string d : dataOnly){
            std::string u = d, sp = d;
            std::replace(u.begin(), u.end(), ' ', '_');
            std::replace(sp.begin(), sp.end(), '_', ' ');
            if(treeSet.count(u) > 0 || treeSet.count(sp) > 0)
                swapFixes++;
        }
        if(swapFixes > 0)
            msg += "Some of them would match if spaces and underscores were swapped (the tree has Homo_sapiens where the data has Homo sapiens, or the reverse). ";
        if(dataOnly.size() == rowsByTaxon.size())
            msg += "No taxon names match at all. The tree's first names are: " + joinNames(std::vector<std::string>(treeTips.begin(), treeTips.begin() + std::min<size_t>(3, treeTips.size()))) + ". ";
        msg += "Names must match exactly, including capitalization.";
        Msg::error(msg);
    }
    if(treeOnly.empty() == false)
        Msg::warning(std::to_string(treeOnly.size()) + " of the " + std::to_string(treeTips.size()) + " taxa in the tree have no data and are left out of the analysis: " + joinNames(treeOnly) + ". If that is not expected, check that the names match exactly.");
    if(rowsByTaxon.size() < 3)
        Msg::error("BURL needs at least 3 taxa that are in both the tree and the data; found " + std::to_string(rowsByTaxon.size()));

    //every taxon must have data BURL can use
    int numMissing = 0, numSingletons = 0, numMultiple = 0;
    for(const auto& kv : rowsByTaxon){
        const std::vector<int>& rows = kv.second;
        for(int r : rows){
            int observed = 0;
            for(int j = 0; j < dat.cols(); j++){
                if(std::isnan(dat(r, j)) == false){
                    observed++;
                    if(settings.getLogTransformData() == true && dat(r, j) <= 0.0)
                        Msg::error("Log-transform (-log T) was requested, but line " + std::to_string(lineOf(r)) + " of the data file (taxon " + kv.first + ") has the value " + std::to_string(dat(r, j)) + " for trait " + settings.getTraitLabel(j) + ". Logs need positive values.");
                }
            }
            if(observed == 0)
                Msg::error("The specimen on line " + std::to_string(lineOf(r)) + " of the data file (taxon " + kv.first + ") has no value for any trait. Remove that row.");
            numMissing += (int)dat.cols() - observed;
        }
        if(rows.size() == 1){
            numSingletons++;
            for(int j = 0; j < dat.cols(); j++)
                if(std::isnan(dat(rows[0], j)))
                    Msg::error("Taxon " + kv.first + " has a single specimen (line " + std::to_string(lineOf(rows[0])) + ") with no value for trait " + settings.getTraitLabel(j) + ". Missing values are only supported for taxa with at least two specimens. Fill in the value or remove the taxon.");
        }else{
            numMultiple++;
            for(int j = 0; j < dat.cols(); j++){
                bool any = false;
                for(int r : rows)
                    if(std::isnan(dat(r, j)) == false)
                        any = true;
                if(any == false)
                    Msg::error("Taxon " + kv.first + " has no observed value for trait " + settings.getTraitLabel(j) + " in any of its " + std::to_string(rows.size()) + " specimens. Every trait needs at least one value in every taxon; remove the trait or the taxon.");
            }
        }
    }
    if(numMultiple == 0 && settings.getSharedVCV() == true)
        Msg::error("-sharedIntraspecific needs at least one taxon with more than one specimen, but every taxon has a single specimen.");
    if(numMultiple == 0 && settings.getMarginalLikelihood() == true)
        Msg::error("-marginalLikelihood needs at least one taxon with more than one specimen, but every taxon has a single specimen.");

    const double pct = 100.0 * (double)numMissing / (double)(dat.rows() * dat.cols());
    std::ostringstream summary;
    summary << rowsByTaxon.size() << " taxa, " << dat.rows() << " specimens, " << dat.cols() << " traits; " << numSingletons << " taxa with a single specimen; " << numMissing << " missing values (" << std::fixed << std::setprecision(1) << pct << "% of cells)";
    std::cout << "Data: " << summary.str() << std::endl;
    std::cout << "-----------------------------------------------------------------------" << std::endl;
    std::string traitList;
    for(int j = 0; j < dat.cols(); j++)
        traitList += (j > 0 ? ", " : "") + settings.getTraitLabel(j);
    settings.appendLog(UserSettings::logLine("Taxa used", std::to_string(rowsByTaxon.size())));
    settings.appendLog(UserSettings::logLine("Specimens", std::to_string(dat.rows())));
    settings.appendLog(UserSettings::logLine("Taxa with a single specimen", std::to_string(numSingletons)));
    settings.appendLog(UserSettings::logLine("Missing values", std::to_string(numMissing)));
    settings.appendLog(UserSettings::logLine("Traits (" + std::to_string(dat.cols()) + ")", traitList));
    settings.appendLog(UserSettings::logLine("Tips in tree", std::to_string(treeTips.size())));
    settings.appendLog(UserSettings::logLine("Tree tips left out (no data)", treeOnly.empty() ? "none" : joinNames(treeOnly)));
}

std::string formatDuration(double seconds) {
    std::ostringstream oss;
    if (seconds < 60.0) {
        oss << std::fixed << std::setprecision(1) << seconds << "s";
    } else if (seconds < 3600.0) {
        int m = static_cast<int>(seconds) / 60;
        int s = static_cast<int>(seconds) % 60;
        oss << m << "m " << s << "s";
    } else {
        int h = static_cast<int>(seconds) / 3600;
        int m = (static_cast<int>(seconds) % 3600) / 60;
        int s = static_cast<int>(seconds) % 60;
        oss << h << "h " << m << "m " << s << "s";
    }
    return oss.str();
}

void printHeader(void) {

    std::cout << std::endl;
    std::cout << "-------------------------------------------------------------------------" << std::endl;
    std::cout << "   BURL - Between and within-group Uncertainty in Rates across Lineages" << std::endl;
    std::cout << "   * Levi Yoder Raskin (University of California, Berkeley)" << std::endl;
    std::cout << "   * John P. Huelsenbeck (University of California, Berkeley)" << std::endl;
    std::cout << "-------------------------------------------------------------------------" << std::endl;
}
