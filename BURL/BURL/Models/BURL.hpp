#ifndef BURL_hpp
#define BURL_hpp

#include "Eigen/Dense"
#include "MultivariateBrownianMotionV2.hpp"

#include <condition_variable>
#include <mutex>
#include <string>
#include <vector>

class IntraspecificHyperParameter;
class ParameterMatrix;
class TipModelV2;
class TipModelInterface;
class TipModel;
class ThreadPool;
class Tree;

class BURL : public MultivariateBrownianMotionV2{

    public:
                                                                                    BURL(Tree* backbone, const std::vector<std::string>& datRN, Eigen::MatrixXd* dat);
                                                                                   ~BURL(void);
        std::vector<std::string>                                                    getParameterNames(void) override;
        std::vector<double>                                                         getParameterString(void) override;
        const IntraspecificHyperParameter*                                          getOmegaHyper(void) const { return omegaHyper; }
        double                                                                      lnLikelihood(void) override;
        double                                                                      lnPriorProbability(void) override;
        void                                                                        print(void) override;
        double                                                                      update(void) override;
        void                                                                        updateForAcceptance(void) override;
        void                                                                        updateForRejection(void) override;
        
    protected:
        enum MoveType { MOVE_TIP, MOVE_SWEEP };
        //functions
        double                                                                      sweep(void);
        double                                                                      jointMeanSweep(void);
        void                                                                        prepareMeanDraw(int k);
        virtual void                                                                drawTipBlock(void);
        virtual void                                                                collectOmegaStatistics(void);
        void                                                                        updateOmegaHyper(void);
        void                                                                        buildPhylogeneticPrecision(void);
        void                                                                        drawEvolutionaryVcv(void);
        void                                                                        refreshEvoVcvInverse(void);
        double                                                                      lnLikelihoodIntegratedOverMeans(void);
        //objects in order of memory footprint
        std::vector<TipModelInterface*>                                             tipModels;
        std::vector<TipModelInterface*>                                             updatableTips;   // tips with >1 observation
        std::vector<TipModelInterface*>                                             withinTipMoveTips; // tips that still own a move
        std::vector<Eigen::LLT<Eigen::MatrixXd>>                                    meanPrecisionLlt;   // Cholesky of Lambda_k = n_k Sigma_k^-1 + q_kk Sigma_evo^-1, one per updatable tip
        std::vector<Eigen::VectorXd>                                                meanDataRhs;        // n_k Sigma_k^-1 ybar_k, one per updatable tip
        std::vector<int>                                                            updatableTipNodeIdxs;
        std::vector<int>                                                            tipNodeIdxs;
        std::vector<std::string>                                                    tipNames;
        std::vector<double>                                                         parmValues;
        std::vector<double>                                                         scratchVec;
        std::vector<double>                                                         omegaScratch;
        TipModelInterface*                                                          updatedTipModel;
        ThreadPool*                                                                 pool;
        IntraspecificHyperParameter*                                                omegaHyper;
        Eigen::MatrixXd                                                             precisionScratch;   // sum_i omega_i Sigma_i^-1
        Eigen::MatrixXd                                                             tipMeansConcat;
        Eigen::MatrixXd                                                             evoCholSaved;
        Eigen::MatrixXd                                                             evoVcvSaved;
        Eigen::MatrixXd                                                             phyloPrecision;
        Eigen::MatrixXd                                                             evoVcvInverse;
        Eigen::VectorXd                                                             meanRhs;
        Eigen::VectorXd                                                             meanDraw;
        Eigen::VectorXd                                                             meanNoise;
        Eigen::VectorXd                                                             phyloNeighborSum;   // sum_{j != i} Q_ij mu_j
        std::mutex                                                                  sweepMutex;
        std::condition_variable                                                     sweepCv;
        int                                                                         sweepRemaining;
        int                                                                         numThreads;
        MoveType                                                                    lastMove;
        double                                                                      tipMoveProbability;
        double                                                                      evoLogDetSaved;
        double                                                                      omegaSaved;
        double                                                                      evoLnLCached;
        double                                                                      evoLnLAccepted;
        double                                                                      evoLnPCached;
        double                                                                      evoLnPAccepted;
        bool                                                                        evoLnLDirty;
        bool                                                                        evoLnPDirty;
        bool                                                                        evoVcvInverseValid; // evoVcvInverse matches varianceCovarianceMatrix
        bool                                                                        updateTipsOn;
};

#endif
