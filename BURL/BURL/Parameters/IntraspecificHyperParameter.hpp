#ifndef IntraspecificHyperParameter_hpp
#define IntraspecificHyperParameter_hpp

#include "Eigen/Dense"

#include <string>
#include <vector>

class RandomVariable;

class IntraspecificHyperParameter{

    public:
        static constexpr double                     defaultPriorScale = 1.0;
        static constexpr double                     dofOffset         = 2.0;
                                                    IntraspecificHyperParameter(int numTraits, double priorScale);
        void                                        appendNames(std::vector<std::string>& names) const;
        void                                        appendValues(std::vector<double>& values) const;
        double                                      drawOmega(RandomVariable* rng) const;
        void                                        drawFromPrior(RandomVariable* rng);
        const Eigen::MatrixXd&                      getPsi(void) const { return psi; }
        const Eigen::MatrixXd&                      getPsiCholLower(void) const { return psiChol; }
        double                                      getLnNormConst(void) const { return lnNormConst; }
        double                                      getPriorScale(void) const { return priorScaleMatrix(0, 0) * priorDof; }
        double                                      getShape(void) const { return shape; }
        unsigned long                               getVersion(void) const { return version; }
        double                                      lnConditionalOrdinate(const Eigen::MatrixXd& psiStar, double a, const std::vector<double>& omegas, const Eigen::MatrixXd& weightedPrecision) const;
        double                                      lnPriorOfHyper(void) const;
        double                                      lnPriorOfOmega(double w) const;
        double                                      nearestShape(double a) const;
        void                                        setState(const Eigen::MatrixXd& m, double a);
        void                                        update(RandomVariable* rng, const std::vector<double>& omegas, const Eigen::MatrixXd& weightedPrecision);

    private:
        int                                         shapeIndex(double a) const;
        void                                        refresh(void);
        void                                        stats(const std::vector<double>& omegas, double& n, double& s, double& l) const;
        double                                      lnKernelShape(double a, double n, double s, double l) const;
        std::vector<double>                         lnPmfShape(double n, double s, double l) const;
        Eigen::MatrixXd                             posteriorScale(const Eigen::MatrixXd& weightedPrecision) const;
        std::vector<double>                         shapeGrid;
        Eigen::MatrixXd                             psi;
        Eigen::MatrixXd                             psiChol;
        Eigen::MatrixXd                             priorScaleMatrix;
        Eigen::MatrixXd                             priorPrecision;
        unsigned long                               version;
        double                                      lnNormConst;
        double                                      lnPriorPsi;
        double                                      shape;
        double                                      dof;
        double                                      priorDof;
        int                                         numTraits;
};

#endif
