#ifndef MarginalLikelihood_hpp
#define MarginalLikelihood_hpp

#include "Eigen/Dense"

#include <string>
#include <vector>

class PocketInterface;
class Tree;

//Implements Chib's method via simplified versions of BURL/BURLSharedVCV
class MarginalLikelihood{
    public:
                                        MarginalLikelihood(
                                            Tree* backbone,
                                            const std::vector<std::string>& datRN,
                                            Eigen::MatrixXd* dat);
                                       ~MarginalLikelihood(void);
        double                          getStdError(void) const { return stdErr; }
        double                          run(void);
        void                            setNumCycles(int n);
    private:
        void                            readOrdinates(void);
        static constexpr double         burnInFraction = 0.1;
        std::vector<std::vector<Eigen::MatrixXd>>   traceMatrices;
        std::vector<std::vector<Eigen::VectorXd>>   traceTipMeans;
        std::vector<Eigen::MatrixXd>    ordinateMatrices; // k=0 evo, k =1+ intra
        std::vector<std::vector<double>>    traceOmegas;
        std::vector<std::string>        traceTipLabels;
        std::vector<std::string>        ordinateLabels;
        std::vector<double>             ordinateOmegas;
        Eigen::MatrixXd                 hyperPsiStar;
        double                          hyperShapeStar = 1.0;
        double                          stdErr = 0.0;
        bool                            hasHyperColumns = false;
        PocketInterface*                pocketModel;
        std::string                     tracerFileName;
        bool                            sharedIntraspecific;
        int                             numTraceSamples = 0;
        int                             numCycles;
};

#endif
