#include <algorithm>
#include <cctype>
#include <iomanip>
#include <iostream>
#include <fstream>
#include <set>
#include <string>
#include <vector>
#include <thread>

#include <climits>
#include <cmath>
#include <ctime>

#include "Eigen/Dense"

#include "Msg.hpp"
#include "UserSettings.hpp"
#include "Utility.hpp"

void UserSettings::appendLog(const std::string& s){
    std::ofstream log(logFile, std::ios::app);
    if (!log.is_open())
        Msg::error("Could not open log file: " + logFile);
    log << s << "\n";
    log.close();
}

void UserSettings::appendMarginalLikelihoodLog(double x, double stdErr){
    std::ofstream log(logFile, std::ios::app);
    if (!log.is_open())
        Msg::error("Could not open log file: " + logFile);

    log << logLine("log Marginal Likelihood", std::to_string(x)) << "\n";
    log << logLine("Marginal Likelihood MC std. error", std::isnan(stdErr) ? "not available (too few samples)" : std::to_string(stdErr)) << "\n";
    log.close();
}

std::string UserSettings::logLine(const std::string& label, const std::string& value){
    std::string l = label + ":";
    if (l.size() < 39)
        l.append(39 - l.size(), ' ');
    return l + value;
}

std::string UserSettings::getTraitLabel(int i){
    if (traitNames.empty())
        return std::to_string(i);
    if (i < 0 || i >= (int)traitNames.size())
        Msg::error("Trait index " + std::to_string(i) + " is out of range");
    return traitNames[i];
}

int UserSettings::getTraitIndex(const std::string& label){
    if (traitNames.empty()){
        try { return std::stoi(label); } catch (const std::exception&) { return -1; }
    }
    for (int i = 0; i < (int)traitNames.size(); i++)
        if (traitNames[i] == label)
            return i;
    return -1;
}

void UserSettings::setTraitNames(const std::vector<std::string>& names){
    std::vector<std::string> clean;
    std::vector<std::string> changed;
    for (size_t k = 0; k < names.size(); k++){
        const std::string raw = Utility::Strings::trim(names[k]);
        std::string n;
        for (char c : raw){
            const bool keep = std::isalnum((unsigned char)c) || c == '.' || c == '-';
            if (keep)
                n += c;
            else if (n.empty() == false && n.back() != '_')
                n += '_';
        }
        while (n.empty() == false && n.back() == '_')
            n.pop_back();
        if (n.empty())
            Msg::error("Column " + std::to_string(k + 2) + " of the data file's header (\"" + raw + "\") has no usable name. Every trait needs a name made of letters and digits.");
        for (size_t j = 0; j < clean.size(); j++)
            if (clean[j] == n)
                Msg::error("Columns " + std::to_string(j + 2) + " and " + std::to_string(k + 2) + " of the data file's header have the same trait name \"" + n + "\".");
        if (n != raw)
            changed.push_back("\"" + raw + "\" -> \"" + n + "\"");
        clean.push_back(n);
    }
    traitNames = clean;
    if (changed.empty() == false){
        std::string ex;
        for (size_t k = 0; k < changed.size() && k < 3; k++)
            ex += (k > 0 ? ", " : "") + changed[k];
        Msg::warning(std::to_string(changed.size()) + " trait name(s) were edited for the output files (spaces and special characters become \"_\"): " + ex + (changed.size() > 3 ? ", ..." : ""));
    }
}

void UserSettings::checkSettings(void) {

    if (settingsInitialized == false)
        Msg::error("Settings are not initialized");
}

void UserSettings::initializeSettings(int argc, const char* argv[]) {
    if (settingsInitialized == true) {
        Msg::warning("Settings have already been initialized");
        return;
    }

    // Defaults
    inputFile       = "";
    inputTree       = "";
    outputFile      = "";
    chainLength     = 100;
    numChains       = 1;
    numThreads      = 1;
    printFrequency  = 1;
    sampleFrequency = 1;
    logTransformData = false;
    marginalLikelihood = false;
    coverageCheck = false;
    sharedVCV = false;
    runk = false;
    numReps = 1;
    numTips = 0;
    numTraits = 0;
    numImp = 0;
    numObs = 0;

    std::vector<std::string> arguments;
    for (int i = 0; i < argc; i++)
        arguments.push_back(std::string(argv[i]));

    executablePath = arguments[0];
    for (size_t k = 1; k < arguments.size(); k++)
        commandLine += (k > 1 ? " " : "") + arguments[k];
    bool chainLengthGiven = false, printFrequencyGiven = false, sampleFrequencyGiven = false;

    // Known flags and whether they take a value
    std::set<std::string> knownFlags = {
        "-i", "-it", "-o",  "-nreps", "-ntips", "-ntraits", "-nimp", "-nobs", "-runk" , "-n", "-p", "-s", "-nt", "-log", "-citation", "-coverage", "-sharedIntraspecific", "-marginalLikelihood", "-help", "-h"
    };
    std::set<std::string> valueFlags = {
        "-i", "-it", "-o", "-n", "-p", "-s", "-c", "-nt", "-log",  "-nreps", "-ntips", "-ntraits", "-nimp", "-nobs", "-runk"
    };

    for (int i = 1; i < (int)arguments.size(); i++) {
        std::string arg = arguments[i];

        // Check it looks like a flag
        if (arg.empty())
            Msg::error("Empty argument at position " + std::to_string(i));

        if (knownFlags.find(arg) == knownFlags.end())
            Msg::error("Unknown flag \"" + arg + "\". Use -help to see valid options.");

        // Help flag (no value)
        if (arg == "-help" || arg == "-h") {
            printHelp();
            exit(0);
            return;
        }
                
        if (arg == "-coverage"){
            coverageCheck = true;
        }
        
        if (arg == "-sharedIntraspecific"){
            sharedVCV = true;
        }
        
        if (arg == "-marginalLikelihood"){
            marginalLikelihood = true;
        }
        
        if (arg == "-citation"){
            std::cout << "Cite BURL as: \n";
            std::cout << "Raskin, L. Y.; Šešelj, M.; Huelsenbeck, J.; Lim, W.; Li, J. K.; Guatelli-Steinberg, D.; O’Hara, M. C.; & Bitarello, B. D. (2026). A hierarchical Bayesian framework accommodates intraspecific and interspecific variation in multivariate traits. bioRxiv. https://doi.org/10.64898/2026.05.28.728593 \n";
            std::cout << "BURL CLI version " << BURL_VERSION << ". \n";
            exit(0);
            return;
        }

        // All remaining flags require a value — check it exists
        if (valueFlags.count(arg)) {
            if (i + 1 >= (int)arguments.size())
                Msg::error("Flag \"" + arg + "\" requires a value but none was provided.");

            std::string val = arguments[++i];

            // Catch accidentally passing another flag as a value
            if (knownFlags.count(val))
                Msg::error("Flag \"" + arg + "\" expects a value, but got another flag \"" + val + "\".");

            if (arg == "-i") {
                inputFile = val;
                std::string ext = (val.length() >= 3) ? val.substr(val.length() - 3) : "";
                std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c){ return (char)std::tolower(c); });
                if (ext != "tsv" && ext != "csv")
                    Msg::warning("Input file \"" + val + "\" does not have a .tsv or .csv extension.");
                readDatDatatype = ext;

            } else if (arg == "-it") {
                inputTree = val;
                std::string lowerVal = val;
                std::transform(lowerVal.begin(), lowerVal.end(), lowerVal.begin(), [](unsigned char c){ return (char)std::tolower(c); });
                bool newickExt = false;
                for (const std::string& e : {".txt", ".nwk", ".newick", ".tre", ".tree"})
                    if (lowerVal.size() > e.size() && lowerVal.compare(lowerVal.size() - e.size(), e.size(), e) == 0)
                        newickExt = true;
                if (newickExt == false)
                    Msg::warning("Input tree file \"" + val + "\" does not end in .txt, .nwk, .newick, .tre or .tree; it will be read as Newick.");

            } else if (arg == "-o") {
                outputFile = val;

            }else if (arg == "-log") {
                if (val == "T" || val == "true")
                    logTransformData = true;
                else if (val == "F" || val == "false")
                    logTransformData = false;
                else
                    Msg::error("Flag \"-log\" expects T/true or F/false, but got \"" + val + "\".");

            }else if (arg == "-runk") {
                if (val == "T" || val == "t" || val == "true")
                    runk = true;
                else if (val == "F" || val == "f" || val == "false")
                    runk = false;
                else
                    Msg::error("Flag \"-runk\" expects T/true or F/false, but got \"" + val + "\".");
            } else {
                // Integer-valued flags
                // Check all characters are digits (allowing leading minus for negative detection)
                bool isNegative = (val[0] == '-');
                std::string digits = isNegative ? val.substr(1) : val;
                bool isInt = !digits.empty() && std::all_of(digits.begin(), digits.end(), ::isdigit);

                if (!isInt)
                    Msg::error("Flag \"" + arg + "\" expects a whole number (for example 1000000, not 1e6), but got \"" + val + "\".");

                long long bigVal = 0;
                try {
                    bigVal = std::stoll(val);
                } catch (const std::exception&) {
                    bigVal = LLONG_MAX;
                }
                if (bigVal > INT_MAX || bigVal < INT_MIN)
                    Msg::error("Flag \"" + arg + "\" value \"" + val + "\" is out of range (the largest allowed value is " + std::to_string(INT_MAX) + ").");
                int intVal = (int)bigVal;

                if (arg == "-n")        { chainLength     = intVal; chainLengthGiven = true; }
                else if (arg == "-p")   { printFrequency  = intVal; printFrequencyGiven = true; }
                else if (arg == "-s")   { sampleFrequency = intVal; sampleFrequencyGiven = true; }
//                else if (arg == "-c")   numChains       = intVal;
                else if (arg == "-nt")  numThreads      = intVal;
                else if (arg == "-ntips")   numTips     = intVal;
                else if (arg == "-ntraits") numTraits   = intVal;
                else if (arg == "-nimp")    numImp      = intVal;
                else if (arg == "-nobs")    numObs      = intVal;
                else if (arg == "-nreps")    numReps      = intVal;
            }
        }
    }

    settingsInitialized = true;

    // ── Post-parse validation  ──────────────────────────────

    if (coverageCheck == false && (chainLengthGiven == false || printFrequencyGiven == false || sampleFrequencyGiven == false)) {
        std::string used;
        if (chainLengthGiven == false) {
            chainLength = 1000000;
            used += " -n " + std::to_string(chainLength);
        }
        if (printFrequencyGiven == false) {
            printFrequency = std::max(1, chainLength / 100);
            used += " -p " + std::to_string(printFrequency);
        }
        if (sampleFrequencyGiven == false) {
            sampleFrequency = std::max(1, chainLength / 1000);
            used += " -s " + std::to_string(sampleFrequency);
        }
        Msg::warning("Not given on the command line, so using:" + used + ". Set -n (chain length), -p (print frequency) and -s (sample frequency) to choose.");
    }

    int maxNumThreads = (int)std::thread::hardware_concurrency();
    if (maxNumThreads <= 0) {
        Msg::warning("Could not determine hardware thread count; defaulting to 1 thread.");
        maxNumThreads = 1;
    }

    if (numChains < 1) {
        Msg::warning("Chains must be >= 1; resetting to 1.");
        numChains = 1;
    }

    if (chainLength < 10) {
        Msg::warning("Chain length " + std::to_string(chainLength) + " is very short; resetting to 10. Expect non-convergence!");
        chainLength = 10;
    }

    if (printFrequency < 1) {
        Msg::warning("Print frequency must be >= 1; resetting to 1.");
        printFrequency = 1;
    }

    if (sampleFrequency < 1) {
        Msg::warning("Sample frequency must be >= 1; resetting to 1.");
        sampleFrequency = 1;
    }

    if (numThreads > 1 && numThreads >= maxNumThreads) {
        Msg::warning("Requested " + std::to_string(numThreads) +
                     " threads, but only " + std::to_string(maxNumThreads) +
                     " available; capping at " + std::to_string(maxNumThreads - 1) + ".");
        numThreads = maxNumThreads - 1;
    }

    if (numChains > 1 && numThreads > numChains) {
        Msg::warning("Threads (" + std::to_string(numThreads) +
                     ") cannot exceed chains (" + std::to_string(numChains) +
                     "); reducing threads to match.");
        numThreads = numChains;
    }

    if (numThreads < 1) {
        Msg::warning("Threads must be >= 1; resetting to 1.");
        numThreads = 1;
    }

    if (outputFile.empty())
        Msg::error("No output file specified (-o). Use -help for usage.");
    
    if(sharedVCV == true && numThreads > 1){
        numThreads = 1;
        Msg::warning("SharedVCV is not parallelized; numThreads > 1 does nothing");
    }
    if (coverageCheck == true) {
        if (numTips < 3)
            Msg::error("Coverage check requires -ntips >= 3. Use -help for usage.");
        if (numTraits < 1)
            Msg::error("Coverage check requires -ntraits >= 1. Use -help for usage.");
        if (numObs < 1)
            Msg::error("Coverage check requires -nobs >= 1. Use -help for usage.");
        if (numReps < 1)
            Msg::error("Coverage check requires -nreps >= 1. Use -help for usage.");
        if (numImp < 0)
            Msg::error("Coverage check requires -nimp >= 0. Use -help for usage.");
    } else {
        if (inputFile.empty())
            Msg::error("No input file specified (-i). Use -help for usage.");
        if (inputTree.empty())
            Msg::error("No input tree file specified (-it). Use -help for usage.");
    }

}

void UserSettings::print(void) {

    checkSettings();
    std::cout << "Input file name:                       " << inputFile << std::endl;
    std::cout << "Input tree file name:                  " << inputTree << std::endl;
    std::cout << "Output file name:                      " << outputFile << std::endl;
    std::cout << "Chain length:                          " << chainLength << std::endl;
    std::cout << "Number of chains:                      " << numChains << std::endl;
    std::cout << "Number of threads:                     " << numThreads << std::endl;
    std::cout << "Shared intraspecific VCV:              " << (sharedVCV ? "true" : "false") << std::endl;
    std::cout << "Print-to-screen frequency:             " << printFrequency << std::endl;
    std::cout << "Chain sampling frequency:              " << sampleFrequency << std::endl;
    std::cout << "-----------------------------------------------------------------------" << std::endl;

}

void UserSettings::printHelp(void){
    std::cout << "Usage: BURL [options]\n";
    std::cout << "Options:\n";
    std::cout << "  -i  <file>    Input file        (expecting TSV or CSV)\n";
    std::cout << "                  *Input file requires rownames labeling species and colnames labeling traits\n";
    std::cout << "  -it <file>    Input tree file   (Newick with branch lengths, e.g. ((A:0.1,B:0.2):0.3,C:0.4);)\n";
    std::cout << "  -o  <name>    Output name; writes <name>_Outfile.tsv (samples) and <name>_log.txt (log)\n";
    std::cout << "  -n  <int>     Chain length in cycles (default 1000000)\n";
    std::cout << "  -p  <int>     Print to screen every p cycles (default n/100)\n";
    std::cout << "  -s  <int>     Save a sample every s cycles (default n/1000)\n";
    std::cout << "  -nt <int>     Threads for the tip-VCV sweep (default 1; only helps for large data sets)\n";
    std::cout << "  -log <T/F>    Log-transform data (T/true or F/false)\n";
    std::cout << "  -marginalLikelihood\n";
    std::cout << "                Estimate the log marginal likelihood (Chib's method) after the MCMC and report it with a\n";
    std::cout << "                Monte Carlo standard error; compare models by the difference in log marginal likelihood\n";
    std::cout << "  -sharedIntraspecific\n";
    std::cout << "                One intraspecific VCV shared by all taxa (serial; ignores -nt)\n";
    std::cout << "-----------------------------------------------------------------------\n";
    std::cout << "  -citation     Print citation and version information for this command line interface\n";
}

void UserSettings::writeLog(void){
    // log file = output file name with any trailing ".tsv" removed, plus "_log.txt"
    const std::string tsv = ".tsv";
    std::string stem = outputFile;
    if (stem.size() >= tsv.size() && stem.compare(stem.size() - tsv.size(), tsv.size(), tsv) == 0)
        stem.erase(stem.size() - tsv.size());
    logFile = stem + "_log.txt";

    std::string existing;
    for (const std::string& f : {logFile, getTraceFile()})
        if (std::ifstream(f).good())
            existing += (existing.empty() ? "" : ", ") + f;
    if (existing.empty() == false)
        Msg::warning("These output files already exist and will be overwritten: " + existing);

    std::ofstream log(logFile);
    if (!log.is_open())
        Msg::error("Could not open log file: " + logFile);

    const std::time_t now = std::time(nullptr);
    char stamp[32];
    std::strftime(stamp, sizeof(stamp), "%Y-%m-%d %H:%M:%S", std::localtime(&now));

    log << logLine("BURL version", BURL_VERSION) << "\n";
    log << logLine("Run started", stamp) << "\n";
    log << logLine("Command line", commandLine) << "\n";
    log << "Input file name:                       " << inputFile << "\n";
    log << "Input tree file name:                  " << inputTree << "\n";
    log << "Output file name:                      " << outputFile << "\n";
    log << "Chain length:                          " << chainLength << "\n";
    log << "Number of chains:                      " << numChains << "\n";
    log << "Number of threads:                     " << numThreads << "\n";
    log << "Shared intraspecific VCV:              " << (sharedVCV ? "true" : "false") << "\n";
    log << "Print-to-screen frequency:             " << printFrequency << "\n";
    log << "Chain sampling frequency:              " << sampleFrequency << "\n";
    log << "Log-transform data:                    " << (logTransformData ? "true" : "false") << "\n";
    log.close();

}

void UserSettings::startTiming(void){
    startTime = std::chrono::steady_clock::now();
}

void UserSettings::endTiming(void){
    std::ofstream log(logFile, std::ios::app);
    auto endTime = std::chrono::steady_clock::now();
    double elapsedMinutes = std::chrono::duration<double, std::ratio<60>>(endTime - startTime).count();
    log << "Time elapsed (minutes):                " << std::fixed << std::setprecision(4) << elapsedMinutes << "\n";
    log.close();
}

void UserSettings::endTiming(std::string s){
    std::ofstream log(logFile, std::ios::app);
    log << "Time elapsed (minutes):                " << s << "\n";
    log.close();
}
