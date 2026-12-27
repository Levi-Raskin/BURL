#include "Inference/MarginalLikelihood.hpp"
#include "Models/BURL.hpp"
#include "Models/BURLSharedVCV.hpp"
#include "Mcmc.hpp"
#include "Msg.hpp"
#include "MetropolisCoupledMcmc.hpp"
#include "ReadTSV.hpp"
#include "ReadCSV.hpp"
#include "SimulateData.hpp"
#include "Tree.hpp"
#include "UserSettings.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>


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
                
                if(numChains > 1){
                    std::vector<Model*> perikymataModels;
                    perikymataModels.resize(numChains);
                    for(int c = 0; c < numChains; c++){
                        if(settings.getSharedVCV() == false)
                            perikymataModels[c] = new BURL(s.getSimulatedTree(), s.getSimulatedRownames(), s.getSimulatedData());
                        else
                            perikymataModels[c] = new BURLSharedVCV(s.getSimulatedTree(), s.getSimulatedRownames(), s.getSimulatedData());
                    }

                    MetropolisCoupledMcmc mcmc(numCycles, pf, sf, perikymataModels);
                    s.startIncrement();
                    mcmc.run();
                    s.endIncrement();
                } else if (numChains == 1){
                    Model* perikymataModel = nullptr;
                    
                    if(settings.getSharedVCV() == false)
                        perikymataModel = new BURL(s.getSimulatedTree(), s.getSimulatedRownames(), s.getSimulatedData());
                    else
                        perikymataModel = new BURLSharedVCV(s.getSimulatedTree(), s.getSimulatedRownames(), s.getSimulatedData());

                    Mcmc mcmc(numCycles, pf, sf, perikymataModel);
                    s.startIncrement();
                    mcmc.run();
                    s.endIncrement();
                    delete perikymataModel;     // releases the sweep's worker threads
                }
                
                // Check coverage
                s.checkCredInt();
                s.print();
            }

            {
                std::cout << "-----------------------------------------------------------------------" << std::endl;
                std::cout << "All " << numReps << " reps completed | MCMC time: "
                          << formatDuration(s.getIncrementedElapsed()) << std::endl;
                std::cout << "-----------------------------------------------------------------------" << std::endl;
            }
            
            s.writeCoverage();
            settings.endTiming(formatDuration(s.getIncrementedElapsed()));

        return 0;
    }else{
        
        //read in raw data
        std::vector<std::string> rawReadDatNames;
        Eigen::MatrixXd readDat;
        if(readDatType == "csv" || readDatType == "CSV"){
            ReadCSV r = ReadCSV(settings.getInputFile(), true, true);
            rawReadDatNames = r.getRownames();
            readDat = r.getEigenMat();
            
        }else if (readDatType == "tsv"|| readDatType == "TSV"){
            ReadTSV r = ReadTSV(settings.getInputFile(), true, true);
            rawReadDatNames = r.getRownames();
            readDat = r.getEigenMat();
        }else{
            Msg::error("Data input file type is " + readDatType + " expecting tsv or csv");
        }
        
        //remove quotation marks if we have them
        for(int i = 0 ; i < rawReadDatNames.size(); i++){
            std::string trimmed_name = rawReadDatNames[i];
            trimmed_name.erase(0, trimmed_name.find_first_not_of('"'));
            trimmed_name.erase(trimmed_name.find_last_not_of('"') + 1);
            rawReadDatNames[i] =trimmed_name;
        }

        //read in tree file
        std::ifstream file(settings.getInputTree());
        if (!file.is_open())
            Msg::error("Error opening tree file: " + settings.getInputFile());
        std::string treeNewick;
        std::getline(file, treeNewick);
        file.close();
        Tree tree = Tree(treeNewick);
        tree.print();
        
        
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
                
            Mcmc mcmc(numCycles, pf, sf, model);
            mcmc.run();
        }
        settings.endTiming();
        
        if (settings.getMarginalLikelihood() == true) {
            MarginalLikelihood estimator = MarginalLikelihood(&tree, rawReadDatNames, &readDat);
            settings.appendMarginalLikelihoodLog(estimator.run());
        }
        
        return 0;
    }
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
