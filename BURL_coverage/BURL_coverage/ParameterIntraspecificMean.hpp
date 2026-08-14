#ifndef ParameterIntraspecificMean_hpp
#define ParameterIntraspecificMean_hpp

#include "Eigen/Dense"
#include "Parameter.hpp"
#include <deque>
#include <string>
#include <vector>

class ParameterIntraspecificVarianceGibbs;
class PhylogeneticModel;

class ParameterIntraspecificMean : public Parameter {

    public:
                                                        ParameterIntraspecificMean(double prob, std::string n, Eigen::MatrixXd* data, PhylogeneticModel* p);
        // running counter instead of an O(window) std::count on every call
        double                                          getAcceptanceRatio(void) {
                                                            if(recentAcceptRej.empty() == true)
                                                                return 0.0;
                                                            return (double)recentAccepts / (double)recentAcceptRej.size();
                                                        }
        bool                                            getAdaptiveProposalActive(void) { return adaptiveProposalActive; }
        const Eigen::VectorXd&                          getValue(void) { return mean[0]; }
        double                                          lnProbability(void);
        void                                            print(void);
        void                                            resetAdaptiveTuning(void) {
                                                            numAcceptances = 0;
                                                            numRejections  = 0;
                                                            recentAcceptRej.clear();
                                                            recentAccepts  = 0;
                                                            ngAdaptive     = 50000;
                                                            windowSize     = 0.1;
                                                            proposalDirty  = true;
                                                            adaptiveProposalActive = true;
                                                        }
        void                                            setNGAdaptive(int n) { ngAdaptive = n; }
        // NOTE: takes the concrete Gibbs VCV type now, so that the cached
        // Cholesky factor and version counter are reachable. TipModelV2 is
        // the only caller and already passes exactly this type.
        void                                            setVarianceCovarianceMatrix(ParameterIntraspecificVarianceGibbs* vcv) { varianceCovariance = vcv; proposalDirty = true; }
        // ---- Gibbs interface --------------------------------------------
        // mu_i | Sigma_i, Sigma_evo, mu_-i, Y_i is available in closed form,
        // so BURL draws it directly and writes the result here. The value
        // goes into the proposed slot exactly as updateMHmvNDraw() would
        // leave it, so updateForAcceptance()/updateForRejection() keep their
        // usual meaning and nothing else in this class has to change. The
        // random-walk machinery below is left intact and simply unused while
        // the Gibbs sweep is switched on.
        void                                            setValue(const Eigen::VectorXd& v) { mean[0] = v; }
        double                                          update(void);
        void                                            updateForAcceptance(void);
        void                                            updateForRejection(void);

    private:
        //functions
        double                                          updateMHmvNDraw(void);
        void                                            recordOutcome(bool accepted);
        //objects oriented in decreasing memory impact
        std::vector<Eigen::VectorXd>                    mean;
        Eigen::MatrixXd                                 proposalCholLower;
        std::deque<bool>                                recentAcceptRej;
        PhylogeneticModel*                              model;
        Eigen::MatrixXd*                                tipData;
        ParameterIntraspecificVarianceGibbs*            varianceCovariance;
        unsigned long                                   cachedVcvVersion;
        unsigned long                                   numAcceptances;
        unsigned long                                   numRejections;
        double                                          windowSize;
        double                                          proposalScale;      // windowSize / sqrt(nObs)
        double                                          targetAcceptanceRate;
        double                                          upperAcceptanceRate;
        double                                          lowerAcceptanceRate;
        bool                                            proposalDirty;
        int                                             recentAccepts;
        int                                             recentWindow;
        int                                             ngAdaptive;
        int                                             nObs;
        int                                             nTraits;
};

#endif
