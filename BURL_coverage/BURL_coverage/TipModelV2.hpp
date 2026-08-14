#ifndef TipModelV2_hpp
#define TipModelV2_hpp

#include "PhylogeneticModel.hpp"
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

class TipModelV2 : public PhylogeneticModel{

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
        // hasIntraspecificParameters(): false for a taxon represented by a
        //   single row (species mean known without error) - it has nothing
        //   to update, so BURL should not waste cycles proposing to it.
        // lastMoveChangedTipMean(): lets BURL skip the contrast pass and the
        //   evolutionary likelihood when the move was a within-tip Gibbs draw.
        bool                                                                hasIntraspecificParameters(void) const { return numRows > 1; }
        bool                                                                lastMoveChangedTipMean(void) const { return meanMoved; }
        void                                                                disableVarianceMove(void);
        // hasWithinTipMoves(): with both the mean and the VCV drawn as joint
        //   Gibbs blocks in BURL, a taxon with complete data has nothing left
        //   in its own move mixture. BURL must not propose to such a taxon,
        //   because update() would have no parameter to pick.
        bool                                                                hasWithinTipMoves(void) const { return numRows > 1 && (hasMissingData == true || updatableParameters.empty() == false); }

        // ---- joint mean Gibbs sweep -------------------------------------
        // The full conditional of mu_i couples the tip likelihood to the
        // Brownian motion prior, i.e. to the tree and the evolutionary VCV,
        // neither of which this class can see. So BURL forms the conditional
        // and hands the draw back through setMean(); everything this class
        // owns - the sufficient statistics and the cached factorization of
        // Sigma_i - is exposed read-only for that purpose.
        void                                                                setMean(const Eigen::VectorXd& m);
        void                                                                commitMeanDraw(void);
        void                                                                revertMeanDraw(void);
        void                                                                disableMeanMove(void);
        int                                                                 getNumObservations(void) const { return numRows; }
        const Eigen::VectorXd&                                              getDataMean(void);
        const Eigen::MatrixXd&                                              getVarianceCholeskyLower(void);

        // ---- joint (optionally parallel) VCV sweep ----------------------
        // Sigma_i | mu_i, Y_i is conditionally independent across taxa, so
        // all of them can be redrawn in one blocked Gibbs step. Phase 1 is
        // the only part that touches the RNG; phase 2 is pure linear algebra
        // on this object and is safe to run on a worker thread.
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
        PhylogeneticModel*                                                  model;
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
        int                                                                 numCols;
        int                                                                 numRows;
        int                                                                 numImputationRejections;
        int                                                                 numImputationAcceptances;
};

#endif /* TipModelV2_hpp */
