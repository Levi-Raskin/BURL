#ifndef BURL_hpp
#define BURL_hpp

#include "Eigen/Dense"
#include "MultivariateBrownianMotionV2.hpp"
#include <string>

class ParameterMatrix;
class ParameterRates;
class ParameterVectorDouble;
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
    private:
        //functions
        void                                                                        calculateTipMeans(void);
        void                                                                        updatePkGibbs(void);
        //objects in order of memory footprint
        std::vector<TipModelV2*>                                                    tipModels;
        std::vector<int>                                                            tipNodeIdxs;
        std::vector<std::string>                                                    tipNames;
        std::vector<double>                                                         parmValues;
        std::vector<double>                                                         scratchVec;
        TipModelV2*                                                                 updatedTipModel;
        Eigen::MatrixXd                                                             scratch;
        Eigen::MatrixXd                                                             tipMeansConcat;
        Eigen::RowVectorXd                                                          savedTipDataRow;
        Tree                                                                        fixedTree;
        bool                                                                        tipUpdate;
        bool                                                                        updateTipsOn;
        bool                                                                        withPhylo; //sim study exploration
        int                                                                         savedTipIdx;
};

#endif
