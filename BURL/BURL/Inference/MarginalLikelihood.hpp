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
    private:
        void                            readOrdinates(void);
        std::vector<std::string>        ordinateLabels;
        std::vector<Eigen::MatrixXd>    ordinateMatrices; // k=0 evo, k =1+ intra
        std::vector<double>             ordinateOmegas;
        BURLPocket*                     pocketModel;
        std::string                     tracerFileName;
        double                          lnMarginalLikelihood;
        bool                            sharedIntraspecific;
};

#endif
