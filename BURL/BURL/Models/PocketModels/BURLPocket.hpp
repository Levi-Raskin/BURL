#ifndef BURLPocket_hpp
#define BURLPocket_hpp

#include "Eigen/Dense"
#include "Models/BURL.hpp"

#include <string>
#include <vector>

class BURLPocket : protected BURL{

    public:
                                        BURLPocket(Tree* backbone, const std::vector<std::string>& datRN, Eigen::MatrixXd* dat);
        // ln of the Monte Carlo average of the accumulated conditional densities, discarding the first
        // burnIn fraction of the accumulated draws: ln( mean_g exp(lnConditionals[g]) )
        double                          getConditionalProbability(double burnIn = 0.1);
        void                            reset(void);
        void                            setEvolVCV(const Eigen::MatrixXd& m);
        // Holds the VCV (and omega) of taxon t fixed. t must have more than one observation.
        void                            setTipVCV(const Eigen::MatrixXd& m, double omega, const std::string& t);
        double                          update(void) override;
        
    protected:
        void                            accummulateConditionalProbability(void);
        Eigen::MatrixXd                 evoVCV;
        std::vector<bool>               tipVCVConditioned;      // indexed like updatableTips
        bool                            evoVCVConditioned;
        std::vector<double>             lnConditionals;         // ln Pr(theta_1 | X), ln Pr(theta_2 | theta_1, X), ... one per sweep
};

#endif
