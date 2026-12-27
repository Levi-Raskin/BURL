#ifndef UserSettings_hpp
#define UserSettings_hpp

#include <chrono>
#include <string>


class UserSettings {

    public:
        static UserSettings&        userSettings(void)
                                        {
                                        static UserSettings us;
                                        return us;
                                        }
        void                        appendMarginalLikelihoodLog(double x);
        void                        appendOutputFile(std::string s) { outputFile = outputFile + s;}
        void                        initializeSettings(int argc, const char* argv[]);
        int                         getChainLength(void) { checkSettings(); return chainLength; }
        bool                        getCoverageCheck(void) { checkSettings(); return coverageCheck; }
        std::string                 getInputFile(void) { checkSettings(); return inputFile; }
        std::string                 getInputTree(void) { checkSettings(); return inputTree; }
        bool                        getLogTransformData(void) { checkSettings(); return logTransformData; }
        bool                        getMarginalLikelihood(void) { checkSettings(); return marginalLikelihood; }
        int                         getNumChains(void) { return numChains; }
        int                         getNumReps(void) { checkSettings(); return numReps; }
        int                         getNumTips(void) { checkSettings(); return numTips; }
        int                         getNumTraits(void) { checkSettings(); return numTraits; }
        int                         getNumImputed(void) { checkSettings(); return numImp; }
        int                         getNumObserved(void) { checkSettings(); return numObs; }
        int                         getNumThreads(void) { return numThreads; }
        std::string                 getOutputFile(void) { checkSettings(); return outputFile; }
        int                         getPrintFrequency(void) { checkSettings(); return printFrequency; }
        bool                        getRankUniformTesting(void) { checkSettings(); return runk; }
        std::string                 getReadDataType(void) { checkSettings(); return readDatDatatype; }
        int                         getSampleFrequency(void) { checkSettings(); return sampleFrequency; }
        bool                        getSharedVCV(void) { checkSettings(); return sharedVCV; }
        void                        print(void);
        void                        printHelp(void);
        void                        startTiming(void);
        void                        endTiming(std::string s);
        void                        endTiming(void);
        void                        writeLog(void);

    private:
                                    UserSettings(void) { settingsInitialized = false; }
                                    UserSettings(const UserSettings& u);
        UserSettings&               operator=(const UserSettings&);
        void                        checkSettings(void);
        std::chrono::steady_clock::time_point startTime;
        std::string                 executablePath;
        std::string                 inputFile;
        std::string                 inputTree;
        std::string                 logFile;
        std::string                 outputFile;
        std::string                 readDatDatatype;
        int                         chainLength;
        int                         numChains;
        int                         numThreads;
        int                         numReps;
        int                         numTips;
        int                         numTraits;
        int                         numImp;
        int                         numObs;
        int                         printFrequency;
        int                         sampleFrequency;
        bool                        coverageCheck;
        bool                        logTransformData;
        bool                        marginalLikelihood;
        bool                        runk;
        bool                        settingsInitialized;
        bool                        sharedVCV;
};

#endif
