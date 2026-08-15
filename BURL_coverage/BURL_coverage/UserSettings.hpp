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
        void                        appendOutputFile(std::string s) { outputFile = outputFile + s;}
        void                        initializeSettings(int argc, const char* argv[]);
        unsigned long               getChainLength(void) { checkSettings(); return chainLength; }
        bool                        getInferDimorphism(void) { checkSettings(); return inferDimorphism; }
        bool                        getLogTransformData(void) { checkSettings(); return logTransformData; }
        bool                        getMeansUseGibbs(void) { checkSettings(); return meansUseGibbs; }
        int                         getNumChains(void) { checkSettings(); return numChains; }
        int                         getNumThreads(void) { checkSettings(); return numThreads; }
        int                         getNumReps(void) { checkSettings(); return numReps; }
        int                         getNumTips(void) { checkSettings(); return numTips; }
        int                         getNumTraits(void) { checkSettings(); return numTraits; }
        int                         getNumImputed(void) { checkSettings(); return numImp; }
        int                         getNumObserved(void) { checkSettings(); return numObs; }
        std::string                 getOutputFile(void) { checkSettings(); return outputFile; }
        int                         getPrintFrequency(void) { checkSettings(); return printFrequency; }
        bool                        getRankUniformTesting(void) { checkSettings(); return runk; }
        std::string                 getReadDataType(void) { checkSettings(); return readDatDatatype; }
        int                         getSampleFrequency(void) { checkSettings(); return sampleFrequency; }
        void                        print(void);
        void                        printHelp(void);
        void                        endTiming(std::string s);
        void                        writeLog(void);

    private:
                                    UserSettings(void) { settingsInitialized = false; }
                                    UserSettings(const UserSettings& u);
        UserSettings&               operator=(const UserSettings&);
        void                        checkSettings(void);
        std::string                 executablePath;
        std::string                 logFile;
        std::string                 outputFile;
        std::string                 readDatDatatype;
        unsigned long               chainLength;
        int                         numChains;
        int                         numThreads;
        int                         numReps;
        int                         numTips;
        int                         numTraits;
        int                         numImp;
        int                         numObs;
        int                         printFrequency;
        int                         sampleFrequency;
        bool                        inferDimorphism;
        bool                        logTransformData;
        bool                        meansUseGibbs;
        bool                        runk;
        bool                        settingsInitialized;
};

#endif
