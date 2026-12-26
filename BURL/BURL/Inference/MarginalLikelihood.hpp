#ifndef MarginalLikelihood_hpp
#define MarginalLikelihood_hpp

#include "Eigen/Dense"

#include <string>
#include <vector>

class BURLPocket;
class Tree;

//Implements Chib's method via simplified versions of BURL/BURLSharedVCV
class MarginalLikelihood{
    public:
                                        MarginalLikelihood(
                                            Tree* backbone,
                                            const std::vector<std::string>& datRN,
                                            Eigen::MatrixXd* dat);
                                       ~MarginalLikelihood(void);
        double                          run(void);
        void                            setNumCycles(int n);
    private:
        double                          calculateLnLikelihood(void);
        double                          calculateLnPosteriorProbability(void);
        double                          calculateLnPriorProbability(void);
        void                            readOrdinates(void);
        static constexpr double         burnInFraction = 0.1;
        std::vector<std::vector<Eigen::MatrixXd>>   traceMatrices;
        std::vector<std::vector<Eigen::VectorXd>>   traceTipMeans;
        std::vector<Eigen::MatrixXd>    ordinateMatrices; // k=0 evo, k =1+ intra
        std::vector<std::vector<double>>    traceOmegas;
        std::vector<std::string>        traceTipLabels;
        std::vector<std::string>        ordinateLabels;
        std::vector<double>             ordinateOmegas;
        BURLPocket*                     pocketModel;
        std::string                     tracerFileName;
        bool                            sharedIntraspecific;
        int                             numTraceSamples = 0;
        int                             numCycles;
};

#endif
