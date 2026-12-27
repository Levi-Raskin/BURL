#ifndef PocketInterface_hpp
#define PocketInterface_hpp

#include "Eigen/Dense"

#include <string>

class PocketInterface{

    public:
        virtual                         ~PocketInterface(void) {}
        virtual void                    accummulateConditionalProbability(void) = 0;
        virtual double                  getConditionalProbability(double burnIn) = 0;
        virtual double                  getConditionalProbabilityStdErr(double burnIn) = 0;
        virtual void                    clearConditionals(void) = 0;
        virtual void                    reset(void) = 0;
        virtual void                    cycle(void) = 0;
        virtual double                  getDof(void) = 0;
        virtual double                  getNumTraits(void) = 0;
        virtual int                     getNumUpdatableTips(void) = 0;
        virtual void                    setEvolOmega(double w) = 0;
        virtual void                    setEvolVCV(const Eigen::MatrixXd& m) = 0;
        virtual double                  snapOmegaShape(double a) = 0;
        virtual void                    setTargetHyper(const Eigen::MatrixXd& psi, double a) = 0;
        virtual void                    setOmegaHyper(const Eigen::MatrixXd& psi, double a) = 0;
        virtual void                    setTipMean(const std::string& t, const Eigen::VectorXd& mu) = 0;
        virtual void                    setTargetTip(const Eigen::MatrixXd& m, const std::string& t) = 0;
        virtual void                    setTipVCV(const Eigen::MatrixXd& m, double omega, const std::string& t) = 0;
        virtual double                  lnIntegratedLikelihood(void) = 0;
        virtual double                  lnPriorAtPins(void) = 0;
};

#endif
