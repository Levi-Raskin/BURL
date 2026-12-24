#ifndef MarginalLikelihood_hpp
#define MarginalLikelihood_hpp

#include "Eigen/Dense"

#include <string>
#include <vector>

class Model;
class Tree;

//Implements Chib's method via simplified versions of BURL/BURLSharedVCV
class MarginalLikelihood{
    public:
                                        MarginalLikelihood(
                                            Tree* backbone,
                                            const std::vector<std::string>& datRN,
                                            Eigen::MatrixXd* dat);
        double                          run(void);
    private:
        void                            sigmaEvoPosteriorDensity(void);
        void                            readOrdinates(void);
        std::vector<std::string>        ordinateLabels;
        std::vector<Eigen::MatrixXd>    ordinateMatrices; // k=0 evo, k =1+ intra
        std::vector<double>             ordinateOmegas;
        Model*                          pocketModel;
        std::string                     tracerFileName;
        bool                            sharedIntraspecific;
};

#endif
