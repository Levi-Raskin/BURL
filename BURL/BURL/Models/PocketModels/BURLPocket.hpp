#ifndef BURLPocket_hpp
#define BURLPocket_hpp

#include "Eigen/Dense"
#include "Models/BURL.hpp"
#include "Models/PocketModels/PocketInterface.hpp"

#include <string>
#include <vector>

class BURLPocket : public BURL, public PocketInterface{

    public:
                                        BURLPocket(Tree* backbone, const std::vector<std::string>& datRN, Eigen::MatrixXd* dat);
        void                            accummulateConditionalProbability(void);
        double                          getConditionalProbability(double burnIn = 0.1);
        double                          getConditionalProbabilityStdErr(double burnIn = 0.1);
        double                          lnIntegratedLikelihood(void);
        double                          lnPriorAtPins(void);
        void                            cycle(void);
        void                            clearConditionals(void) { lnConditionals.clear(); }   // keeps every pin; starts a new ordinate
        void                            reset(void);                                         // clears the accumulator, the target and every tip pin
        double                          getDof(void) { return BURL::MultivariateBrownianMotionV2::dof; }
        double                          getNumTraits(void) { return BURL::MultivariateBrownianMotionV2::numberOfTraits; }
        int                             getNumUpdatableTips(void) { return (int)BURL::updatableTips.size(); }
        void                            setEvolOmega(double w) { BURL::setOmega(w); BURL::evoLnPDirty = true; }
        void                            setEvolVCV(const Eigen::MatrixXd& m);
        double                          snapOmegaShape(double a);
        void                            setTargetHyper(const Eigen::MatrixXd& psi, double a);
        void                            setOmegaHyper(const Eigen::MatrixXd& psi, double a);
        void                            setTipMean(const std::string& t, const Eigen::VectorXd& mu);
        void                            setTargetTip(const Eigen::MatrixXd& m, const std::string& t);   // tip t stays free; accumulate the density of m
        void                            setTipVCV(const Eigen::MatrixXd& m, double omega, const std::string& t);   // pins tip t (and ends its role as target)
        double                          update(void) override;
        
    protected:
        Eigen::MatrixXd                 evoVCV;
        std::vector<bool>               tipVCVConditioned;      // indexed like updatableTips
        bool                            evoVCVConditioned;
        bool                            hyperConditioned;
        bool                            targetHyper;
        Eigen::MatrixXd                 targetHyperPsi;
        double                          targetHyperShape;
        int                             targetTip;              // index into updatableTips of the tip whose VCV ordinate is accumulated; -1 = the evo VCV
        Eigen::MatrixXd                 targetVCV;              // the point at which the target tip's density is evaluated
        std::vector<double>             lnConditionals;         // ln Pr(theta_1 | X), ln Pr(theta_2 | theta_1, X), ... one per sweep
};

#endif
