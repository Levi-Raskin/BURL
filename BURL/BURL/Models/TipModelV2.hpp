#ifndef TipModelV2_hpp
#define TipModelV2_hpp

#include "TipModelInterface.hpp"
#include "Eigen/Dense"
#include <map>
#include <string>
#include <vector>

class BURL;
class Parameter;
class ParameterIntraspecificMean;
class ParameterIntraspecificVarianceGibbs;
class ParameterDouble;
class RandomVariable;

class TipModelV2 : public TipModelInterface {

    public:
                                                                            TipModelV2(std::string tn, Eigen::MatrixXd d, BURL* m);
                                                                           ~TipModelV2(void);
        const Eigen::VectorXd&                                              getTipMean(void);
        std::vector<std::string>                                            getParameterNames(void);
        std::vector<double>                                                 getParameterString(void);
        double                                                              lnLikelihood(void);
        double                                                              lnPriorProbability(void);
        void                                                                print(void);
        double                                                              update(void);
        void                                                                updateForAcceptance(void);
        void                                                                updateForRejection(void);

        // ---- interface used by BURL ------------------------------------
        bool                                                                hasIntraspecificParameters(void) const { return numRows > 1; }
        bool                                                                lastMoveChangedTipMean(void) const { return meanMoved; }
        void                                                                disableVarianceMove(void);
        bool                                                                hasWithinTipMoves(void) const { return numRows > 1 && (hasMissingData == true || updatableParameters.empty() == false); }

        // ---- joint mean Gibbs sweep -------------------------------------
        void                                                                setMean(const Eigen::VectorXd& m);
        void                                                                commitMeanDraw(void);
        void                                                                revertMeanDraw(void);
        void                                                                disableMeanMove(void);
        int                                                                 getNumObservations(void) const { return numRows; }
        const Eigen::VectorXd&                                              getDataMean(void);
        const Eigen::MatrixXd&                                              getVarianceCholeskyLower(void);
        const Eigen::MatrixXd&                                              getVarianceInverse(void);

        // ---- joint (optionally parallel) VCV sweep ----------------------
        void                                                                drawVarianceBartlett(RandomVariable* rng);
        void                                                                completeVarianceDraw(void);
        void                                                                commitVarianceDraw(void);
        void                                                                revertVarianceDraw(void);

    private:
        //functions
        double                                                              computeLnLikelihood(void);
        double                                                              computeLnPriorProbability(void);
        void                                                                refreshLikelihoodCaches(void);
        void                                                                refreshPatternCaches(void);
        void                                                                rebuildUpdatableParameters(void);
        void                                                                updateTipDataComplete(void);
        void                                                                updatePkGibbs(void);
        //objects ordered by memory footprint
        Eigen::MatrixXd                                                     tipDataIncomplete; //raw data; stays pristine
        Eigen::MatrixXd                                                     tipDataComplete;   //used to calc. likelihood of intraspecific parms
        std::vector<Eigen::MatrixXd>                                        patternObsData;    //observed columns per pattern; never changes
        std::vector<Eigen::MatrixXd>                                        patternGain;       //Sigma12 Sigma22^-1 per pattern
        std::vector<Eigen::MatrixXd>                                        patternCondChol;   //chol of the conditional VCV per pattern
        Eigen::MatrixXd                                                     scratchMat;
        Eigen::MatrixXd                                                     sigma11;
        Eigen::MatrixXd                                                     sigma12;
        Eigen::MatrixXd                                                     sigma22;
        Eigen::MatrixXd                                                     sigmaCond;
        Eigen::VectorXd                                                     u1;
        Eigen::VectorXd                                                     u2;
        Eigen::VectorXd                                                     x2MinusU2;
        Eigen::VectorXd                                                     uCond;
        Eigen::VectorXd                                                     newVals;
        Eigen::VectorXd                                                     xDiff;
        Eigen::VectorXd                                                     mu;
        Eigen::VectorXd                                                     scratchVec;
        std::map<std::pair<int, int>, ParameterDouble*>                     missingPkVals;
        std::vector<std::string>                                            parmNames;
        std::vector<double>                                                 parmValues;
        std::vector<std::vector<int>>                                       patternMissingIdx;
        std::vector<std::vector<int>>                                       patternObsIdx;
        std::vector<std::vector<int>>                                       patternRows;
        std::vector<ParameterDouble*>                                       updatedImpPkDoubles;
        std::vector<std::pair<int,int>>                                     updatedImpPkIdx;
        std::vector<Parameter*>                                             updatableParameters; // parameters with nonzero proposal probability
        Model*                                                  model;
        ParameterIntraspecificMean*                                         taxonMean;
        ParameterIntraspecificVarianceGibbs*                                taxonVariance;
        std::string                                                         tipName;
        unsigned long                                                       dataVersion;
        unsigned long                                                       lnLCacheVcvVersion;
        unsigned long                                                       lnLCacheDataVersion;
        unsigned long                                                       patternCacheVcvVersion;
        double                                                              traceTerm;    // trace(Sigma^-1 * centred scatter)
        double                                                              sigmaLogDet;
        double                                                              cachedLnL;
        double                                                              cachedLnP;
        double                                                              acceptedLnL;
        double                                                              acceptedLnP;
        double                                                              log2pi;
        double                                                              numCnumR;
        double                                                              term1;
        bool                                                                lnLDirty;
        bool                                                                lnPDirty;
        bool                                                                lnLCacheValid;
        bool                                                                patternCacheValid;
        bool                                                                hasMissingData;
        bool                                                                gibbsPkUpdate;
        bool                                                                meanMoved;
        bool                                                                printFull;
        int                                                                 numCols;
        int                                                                 numRows;
        int                                                                 numImputationRejections;
        int                                                                 numImputationAcceptances;
};

#endif /* TipModelV2_hpp */
