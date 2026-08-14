#ifndef ParameterIntraspecificVarianceGibbs_hpp
#define ParameterIntraspecificVarianceGibbs_hpp

#include "Eigen/Dense"
#include "Parameter.hpp"
#include "ParameterMatrix.hpp"
#include <string>
#include <vector>

class ParameterIntraspecificMean;
class PhylogeneticModel;
class RandomVariable;

class ParameterIntraspecificVarianceGibbs : public ParameterMatrix {

    public:
                                                        ParameterIntraspecificVarianceGibbs(double prob, std::string n, Eigen::MatrixXd* data, PhylogeneticModel* p);
        double                                          getAcceptanceRatio(void) { return ((double)numAcceptances)/((double)(numAcceptances+numRejections)); }
        bool                                            getAdaptiveProposalActive(void);
        const Eigen::MatrixXd&                          getValue(void);
        double                                          lnProbability(void);
        void                                            print(void);
        void                                            setMean(ParameterIntraspecificMean* m) { mean = m; }
        double                                          update(void);
        void                                            updateForAcceptance(void);
        void                                            updateForRejection(void);

        // ---- cached factorization of the current value ------------------
        // Downstream code (the tip likelihood, the mean's random-walk
        // proposal, the missing-data conditionals) all need chol(Sigma) and
        // log|Sigma|. The Gibbs draw already has to factorize, so hand the
        // factor out instead of letting three other places redo it.
        // `version` ticks every time value[0] changes: use it to invalidate
        // anything you derive from Sigma.
        const Eigen::MatrixXd&                          getCholeskyLower(void) const { return cholLower; }
        double                                          getLogDeterminant(void) const { return logDet; }
        unsigned long                                   getVersion(void) const { return version; }

        // ---- cached sufficient statistics of the data -------------------
        // sum_i (y_i - mu)(y_i - mu)^T = Sc + n (ybar - mu)(ybar - mu)^T
        // with Sc the centred scatter. Sc and ybar depend only on the data,
        // so the O(n p^2) pass happens once per data change instead of once
        // per Gibbs draw, and the draw itself becomes O(p^2).
        // Call markDataDirty() whenever tipDataComplete changes (imputation).
        void                                            markDataDirty(void) { dataMomentsDirty = true; }
        void                                            refreshDataMoments(void);
        const Eigen::VectorXd&                          getDataMean(void) { refreshDataMoments(); return dataMean; }
        const Eigen::MatrixXd&                          getCenteredScatter(void) { refreshDataMoments(); return centeredScatter; }

        // ---- split Gibbs draw, for the joint (parallel) VCV sweep --------
        // drawBartlettFactor() is the only half that touches the RNG and
        // must run on the calling thread; completeGibbsDraw() is pure linear
        // algebra on this object's own storage and is thread safe.
        void                                            drawBartlettFactor(RandomVariable* rng);
        void                                            completeGibbsDraw(void);

    private:
        //functions
        void                                            refreshFactorization(void);
        //Objects ordered by memory footprint
        std::vector<Eigen::MatrixXd>                    value;
        Eigen::MatrixXd                                 centered;
        Eigen::MatrixXd                                 centeredScatter;
        Eigen::MatrixXd                                 psi;
        Eigen::MatrixXd                                 psiCholLower;
        Eigen::MatrixXd                                 psiN;
        Eigen::MatrixXd                                 psiNCholLower;
        Eigen::MatrixXd                                 bartlett;
        Eigen::MatrixXd                                 cholLower;
        Eigen::MatrixXd                                 savedCholLower;
        Eigen::MatrixXd                                 scratchMat;
        Eigen::MatrixXd                                 lnPScratch;
        Eigen::LLT<Eigen::MatrixXd>                     lltValue;
        Eigen::LLT<Eigen::MatrixXd>                     lltPsiN;
        Eigen::VectorXd                                 dataMean;
        Eigen::VectorXd                                 meanDiff;
        PhylogeneticModel*                              model;
        ParameterIntraspecificMean*                     mean;
        Eigen::MatrixXd*                                tipData;
        unsigned long                                   version;
        double                                          dof;
        double                                          dofN;
        double                                          logDet;
        double                                          savedLogDet;
        double                                          lnIWnormConst;
        double                                          cachedlnP;
        bool                                            useCachedLnP;
        bool                                            dataMomentsDirty;
        int                                             numAcceptances;
        int                                             numRejections;
        int                                             numtraits;
        int                                             nObs;
};

#endif /* ParameterIntraspecificVarianceGibbs_hpp */
