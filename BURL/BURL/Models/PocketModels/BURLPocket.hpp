#ifndef BURLPocket_hpp
#define BURLPocket_hpp

#include "Eigen/Dense"
#include "Models/BURL.hpp"

#include <vector>

class BURLPocket : protected BURL{

    public:
                                        BURLPocket(Tree* backbone, const std::vector<std::string>& datRN, Eigen::MatrixXd* dat);
        double                          getConditionalProbability(void) { return conditionalProbability / (double) numMonteCarlo; }
        void                            reset(void);
        void                            setEvolVCV(Eigen::MatrixXd& m) {
                                            BURL::evoVcvSaved = m;
                                            BURL::refreshEvoFactorization();
                                            evoVCVConditioned = true; }
        void                            setTipVCV(Eigen::MatrixXd& m, std::string& t);
        double                          update(void) override;
        
    protected:
        void                            accummulateConditionalProbability(void);
        double                          conditionalProbability; // tracks Pr(theta_1 | X), Pr(theta_2 | theta_1, X), ...
        Eigen::MatrixXd                 evoVCV;
        std::vector<bool>               tipVCVConditioned;
        bool                            evoVCVConditioned;
        int                             numMonteCarlo;
};

#endif
