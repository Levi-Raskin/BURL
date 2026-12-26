#ifndef ParameterIntraspecificVarianceGibbs_hpp
#define ParameterIntraspecificVarianceGibbs_hpp

#include "Eigen/Dense"
#include "Parameter.hpp"
#include "ParameterMatrix.hpp"
#include <string>
#include <vector>

class ParameterIntraspecificMean;
class Model;
class IntraspecificHyperParameter;
class RandomVariable;

class ParameterIntraspecificVarianceGibbs : public ParameterMatrix {

    public:
                                                        ParameterIntraspecificVarianceGibbs(double prob, std::string n, Eigen::MatrixXd* data, Model* p, const IntraspecificHyperParameter* h);
        void                                            copyStateFrom(ParameterIntraspecificVarianceGibbs& src); // Sigma, its factorization and inverse, and omega
        void                                            drawBartlettFactor(RandomVariable* rng);
        void                                            completeGibbsDraw(void);
        double                                          getAcceptanceRatio(void) { return ((double)numAcceptances)/((double)(numAcceptances+numRejections)); }
        bool                                            getAdaptiveProposalActive(void);
        const Eigen::MatrixXd&                          getCenteredScatter(void) { refreshDataMoments(); return centeredScatter; }
        const Eigen::MatrixXd&                          getCholeskyLower(void) const { return cholLower; }
        const Eigen::VectorXd&                          getDataMean(void) { refreshDataMoments(); return dataMean; }
        double                                          getLogDeterminant(void) const { return logDet; }
        const Eigen::MatrixXd&                          getInverse(void); // Sigma^-1, recomputed only when the VCV has changed
        double                                          getOmega(void){ return omega; }
        const Eigen::MatrixXd&                          getValue(void);
        unsigned long                                   getVersion(void) const { return version; }
        double                                          lnProbability(void);
        void                                            markDataDirty(void) { dataMomentsDirty = true; }
        void                                            print(void);
        void                                            refreshDataMoments(void);
        void                                            refreshIWPosterior(void);
        void                                            setMean(ParameterIntraspecificMean* m) { mean = m; }
        void                                            setValue(Eigen::MatrixXd& m) { value[0] = value[1] = m; }
        void                                            pinState(const Eigen::MatrixXd& m, double w); // VCV and omega, fully factorized and committed
        void                                            setOmega(double w);              // sets omega and everything derived from it
        void                                            syncNumObservations(void);
        double                                          update(void);
        void                                            updateForAcceptance(void);
        void                                            updateForRejection(void);
        void                                            updateOmega(const Eigen::MatrixXd& sigmaCholLower); // Gibbs draw of omega | Sigma

        // ---- Chib's marginal likelihood stuff-----------------
        const Eigen::MatrixXd&                          getPsiN(void) { return psiN; }
        double                                          getDofN(void) { return dofN; }

    private:
        //functions
        void                                            refreshBase(void);
        void                                            refreshFactorization(void);
        void                                            syncScale(void);
        //Objects ordered by memory footprint
        std::vector<Eigen::MatrixXd>                    value;
        Eigen::MatrixXd                                 centered;
        Eigen::MatrixXd                                 centeredScatter;
        Eigen::MatrixXd                                 psiBase;            // Psi0, the base scale matrix held by the hyper-parameter
        Eigen::MatrixXd                                 psiBaseCholLower;
        Eigen::MatrixXd                                 psi;                // effective IW scale, omega * psiBase
        Eigen::MatrixXd                                 psiCholLower;       // Cholesky factor of psi
        Eigen::MatrixXd                                 psiN;
        Eigen::MatrixXd                                 psiNCholLower;
        Eigen::MatrixXd                                 bartlett;
        Eigen::MatrixXd                                 cholLower;
        Eigen::MatrixXd                                 inverse;
        Eigen::MatrixXd                                 savedCholLower;
        Eigen::MatrixXd                                 scratchMat;
        Eigen::MatrixXd                                 lnPScratch;
        Eigen::LLT<Eigen::MatrixXd>                     lltValue;
        Eigen::LLT<Eigen::MatrixXd>                     lltPsiN;
        Eigen::VectorXd                                 dataMean;
        Eigen::VectorXd                                 meanDiff;
        Model*                                          model;
        ParameterIntraspecificMean*                     mean;
        const IntraspecificHyperParameter*              hyper;
        Eigen::MatrixXd*                                tipData;
        unsigned long                                   version;
        unsigned long                                   inverseVersion;
        unsigned long                                   hyperVersion;
        double                                          cachedlnP;
        double                                          dof;
        double                                          dofN;
        double                                          logDet;
        double                                          savedLogDet;
        double                                          lnIWnormConstBase;  // IW normalizing constant for scale psiBase
        double                                          lnIWnormConst;      // ... for the effective scale omega * psiBase
        double                                          omega;
        double                                          savedOmega;
        bool                                            useCachedLnP;
        bool                                            dataMomentsDirty;
        int                                             numAcceptances;
        int                                             numRejections;
        int                                             numtraits;
        int                                             nObs;
};

#endif /* ParameterIntraspecificVarianceGibbs_hpp */
