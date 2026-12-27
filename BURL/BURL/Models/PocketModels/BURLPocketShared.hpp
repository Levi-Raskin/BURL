#ifndef BURLPocketShared_hpp
#define BURLPocketShared_hpp

#include "Eigen/Dense"
#include "Models/BURLSharedVCV.hpp"
#include "Models/PocketModels/PocketInterface.hpp"

#include <string>
#include <vector>

class BURLPocketShared : public BURLSharedVCV, public PocketInterface{

    public:
                                        BURLPocketShared(Tree* backbone, const std::vector<std::string>& datRN, Eigen::MatrixXd* dat);
        void                            accummulateConditionalProbability(void);
        double                          getConditionalProbability(double burnIn = 0.1);
        double                          getConditionalProbabilityStdErr(double burnIn = 0.1);
        double                          lnIntegratedLikelihood(void);
        double                          lnPriorAtPins(void);
        void                            cycle(void);
        void                            clearConditionals(void) { lnConditionals.clear(); }
        void                            reset(void);
        double                          getDof(void) { return BURL::MultivariateBrownianMotionV2::dof; }
        double                          getNumTraits(void) { return BURL::MultivariateBrownianMotionV2::numberOfTraits; }
        int                             getNumUpdatableTips(void) { return (int)BURL::updatableTips.size(); }
        void                            setEvolOmega(double w) { BURL::setOmega(w); BURL::evoLnPDirty = true; }
        void                            setEvolVCV(const Eigen::MatrixXd& m);
        double                          snapOmegaShape(double a);
        void                            setTargetHyper(const Eigen::MatrixXd& psi, double a);
        void                            setOmegaHyper(const Eigen::MatrixXd& psi, double a);
        void                            setTipMean(const std::string& t, const Eigen::VectorXd& mu);
        void                            setTargetTip(const Eigen::MatrixXd& m, const std::string& t);
        void                            setTipVCV(const Eigen::MatrixXd& m, double omega, const std::string& t);
        double                          update(void) override;
        
    protected:
        Eigen::MatrixXd                 evoVCV;
        Eigen::MatrixXd                 targetVCV;
        std::vector<double>             lnConditionals;
        bool                            pinned;
        bool                            hasTarget;
        bool                            hyperConditioned;
        bool                            targetHyper;
        Eigen::MatrixXd                 targetHyperPsi;
        double                          targetHyperShape;
};

#endif
