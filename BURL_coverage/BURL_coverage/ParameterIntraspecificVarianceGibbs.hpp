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
        const Eigen::MatrixXd&                          getCholeskyLower(void) const { return cholLower; }
        double                                          getLogDeterminant(void) const { return logDet; }
        unsigned long                                   getVersion(void) const { return version; }
        void                                            markDataDirty(void) { dataMomentsDirty = true; }
        void                                            syncNumObservations(void);
        void                                            refreshDataMoments(void);
        const Eigen::VectorXd&                          getDataMean(void) { refreshDataMoments(); return dataMean; }
        const Eigen::MatrixXd&                          getCenteredScatter(void) { refreshDataMoments(); return centeredScatter; }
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
