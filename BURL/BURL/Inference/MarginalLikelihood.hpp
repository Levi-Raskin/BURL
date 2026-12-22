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
        // Reads the trace written by the main run and sets the reference point theta*
        // to the posterior mean of every VCV and omega (first 10% of samples discarded).
        // The mean of positive-definite matrices is positive definite, so theta* is a valid point.
        // Entry k of the three vectors below describes one VCV, in the order the trace lists them:
        // "evo" first, then "intra" (shared model) or one entry per taxon with more than one observation.
        void                            readOrdinateMatrices(void);
        std::vector<std::string>        ordinateLabels;
        std::vector<Eigen::MatrixXd>    ordinateMatrices;
        std::vector<double>             ordinateOmegas;
        Model*                          pocketModel;
        bool                            sharedIntraspecific;
};

#endif
