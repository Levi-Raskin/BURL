#ifndef Mcmc_hpp
#define Mcmc_hpp

#include "WriteTSV.hpp"
class Model;

class Mcmc {
    public:
                                Mcmc(void) = delete;
                                Mcmc(int ng, int pf, int sf, Model* m);
        void                    run(void);
    
    private:
        void                    sample(int n, double lnL);
        Model*      model;
        WriteTSV                w;
        std::string             tracerFileName;
        int                     numCycles;
        int                     printFrequency;
        int                     sampleFrequency;
};

#endif
