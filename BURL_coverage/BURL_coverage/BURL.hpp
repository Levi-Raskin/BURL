#ifndef BURL_hpp
#define BURL_hpp

#include "Eigen/Dense"
#include "MultivariateBrownianMotionV2.hpp"

#include <condition_variable>
#include <mutex>
#include <string>
#include <vector>

class ParameterMatrix;
class ParameterRates;
class ParameterVectorDouble;
class ThreadPool;
class TipModelV2;
class TipModel;
class Tree;

class BURL : public MultivariateBrownianMotionV2{

    public:
                                                                                    BURL(Tree* backbone, std::vector<std::string> datRN, Eigen::MatrixXd* dat);
                                                                                   ~BURL(void);
        std::vector<std::string>                                                    getParameterNames(void) override;
        std::vector<double>                                                         getParameterString(void) override;
        double                                                                      lnLikelihood(void) override;
        double                                                                      lnPriorProbability(void) override;
        void                                                                        print(void) override;
        double                                                                      update(void) override;
        void                                                                        updateForAcceptance(void) override;
        void                                                                        updateForRejection(void) override;

        // ---- tuning knobs, call right after construction -----------------
        void                                                                        setNumberOfThreads(int n);

    private:
        enum MoveType { MOVE_TIP, MOVE_JOINT_VCV, MOVE_JOINT_MEAN, MOVE_EVO_VCV };
        //functions
        double                                                                      jointVarianceSweep(void);
        double                                                                      jointMeanSweep(void);
        void                                                                        buildPhylogeneticPrecision(void);
        void                                                                        drawEvolutionaryVcv(void);
        void                                                                        refreshEvoFactorization(void);
        double                                                                      evoLnLikelihood(void);
        double                                                                      evoLnPriorProbability(void);
        //objects in order of memory footprint
        std::vector<TipModelV2*>                                                    tipModels;
        std::vector<TipModelV2*>                                                    updatableTips;   // tips with >1 observation
        std::vector<TipModelV2*>                                                    withinTipMoveTips; // tips that still own a move
        std::vector<int>                                                            updatableTipNodeIdxs;
        std::vector<int>                                                            withinTipMoveNodeIdxs;
        std::vector<int>                                                            tipNodeIdxs;
        std::vector<std::string>                                                    tipNames;
        std::vector<double>                                                         parmValues;
        std::vector<double>                                                         scratchVec;
        TipModelV2*                                                                 updatedTipModel;
        ThreadPool*                                                                 pool;
        Eigen::MatrixXd                                                             tipMeansConcat;
        Eigen::MatrixXd                                                             evoChol;
        Eigen::MatrixXd                                                             evoCholSaved;
        Eigen::MatrixXd                                                             evoVcvSaved;
        Eigen::MatrixXd                                                             evoBartlett;
        Eigen::MatrixXd                                                             evoScratch;
        Eigen::MatrixXd                                                             evoPsiNCholLower;
        Eigen::MatrixXd                                                             psiCholLower;
        Eigen::MatrixXd                                                             lnPScratch;
        // Q = C^-1 - C^-1 1 1' C^-1 / (1' C^-1 1), the precision the contrast
        // likelihood puts on the tip means. Depends only on the tree, which is
        // fixed, so it is built once. Indexed by tip node index.
        Eigen::MatrixXd                                                             phyloPrecision;
        Eigen::MatrixXd                                                             evoVcvInverse;
        Eigen::MatrixXd                                                             meanPrecision;      // Lambda_i
        Eigen::MatrixXd                                                             meanDataPrecision;  // n_i Sigma_i^-1
        Eigen::VectorXd                                                             meanRhs;
        Eigen::VectorXd                                                             meanDraw;
        Eigen::VectorXd                                                             meanNoise;
        Eigen::VectorXd                                                             phyloNeighborSum;   // sum_{j != i} Q_ij mu_j
        Eigen::LLT<Eigen::MatrixXd>                                                 lltEvo;
        Eigen::LLT<Eigen::MatrixXd>                                                 lltEvoPsiN;
        Eigen::LLT<Eigen::MatrixXd>                                                 lltMeanPrecision;
        Eigen::RowVectorXd                                                          savedTipDataRow;
        Tree                                                                        fixedTree;
        std::mutex                                                                  sweepMutex;
        std::condition_variable                                                     sweepCv;
        int                                                                         sweepRemaining;
        int                                                                         numThreads;
        MoveType                                                                    lastMove;
        double                                                                      jointVcvProbability;
        double                                                                      jointMeanProbability;
        double                                                                      tipMoveProbability;
        double                                                                      evoLogDet;
        double                                                                      evoLogDetSaved;
        double                                                                      treeLnP;
        double                                                                      lnIWnormConst;
        double                                                                      evoLnLCached;
        double                                                                      evoLnLAccepted;
        double                                                                      evoLnPCached;
        double                                                                      evoLnPAccepted;
        bool                                                                        evoLnLDirty;
        bool                                                                        evoLnPDirty;
        bool                                                                        tipMeanMoved;
        bool                                                                        updateTipsOn;
        bool                                                                        withPhylo; //sim study exploration
        int                                                                         savedTipIdx;
};

#endif
