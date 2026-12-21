//
//  MultivariateBrownianMotionV2.hpp
//  phylo-master
//
//  Created by Levi Raskin on 2/28/26.
//

#ifndef MultivariateBrownianMotionV2_hpp
#define MultivariateBrownianMotionV2_hpp


#include "Eigen/Dense"
#include "Trees/Node.hpp"
#include "Models/Model.hpp"
#include "Trees/Tree.hpp"

#include <map>
#include <string>
#include <vector>

class Node;
class Parameter;
class ParameterDouble;
class ParameterMatrix;
class ParameterTree;

class MultivariateBrownianMotionV2 : public Model{
    public:
                                                                            MultivariateBrownianMotionV2();
                                                                           ~MultivariateBrownianMotionV2(void);
        void                                                                addData(std::vector<std::string> rn, Eigen::MatrixXd* data);
        std::vector<std::string>                                            getParameterNames(void);
        std::vector<double>                                                 getParameterString(void);
        double                                                              lnLikelihood(void);
        double                                                              lnPriorProbability(void);
        void                                                                print(void);
        void                                                                setTree(Tree* t);
        double                                                              update(void);
        void                                                                updateForAcceptance(void);
        void                                                                updateForRejection(void);

    protected:
        //functions
        void                                                                instantiateIndependentContrasts(void);
        void                                                                normalizeProposalProbability(void);
        void                                                                populateObservedData();
        void                                                                updateOmega(void); // draw from the posterior distribution for Psi scale
        void                                                                updateVarianceCovarianceMatrix(void);
        
        // Tip data
        // indexed rowise by tip index-- tip 0 corresponds to row 0 etc.
        std::vector<Eigen::VectorXd>                                        nodeVals;
        Eigen::MatrixXd                                                     contrasts;
        int                                                                 numContrasts;
        std::vector<std::pair<int, double>>                                 modifiedBranches;
        std::vector<double>                                                 branchLength;
        std::vector<std::string>                                            originalDataRownames;
        std::vector<Node*>                                                  dpseq;
        std::vector<Node*>                                                  nDesc;
        Eigen::MatrixXd                                                     tipData;
        Eigen::MatrixXd                                                     contrastScatterMatrix;
        Eigen::MatrixXd                                                     varianceCovarianceMatrix;
        Eigen::MatrixXd                                                     psi;
        Eigen::MatrixXd                                                     psiN;
        Eigen::MatrixXd                                                     scratch;
        Eigen::VectorXd                                                     mu0;
        Eigen::MatrixXd*                                                    originalData;
        ParameterTree*                                                      treeParam;
        Node*                                                               root;
        double                                                              cachedLnL;
        double                                                              cachedLnP;
        bool                                                                branchLengthsInstantiated;
        bool                                                                fixedTree;
        double                                                              dof;
        double                                                              dofN;
        double                                                              lambda;
        double                                                              lambdaN;
        double                                                              log2Pi;
        double                                                              omega; // hyperprior on VCV scale 
        int                                                                 numberOfInternalNodes;
        int                                                                 numberOfNodes;
        int                                                                 numberOfTips;
        int                                                                 numberOfTraits;
};

#endif /* MultivariateBrownianMotionV2_hpp */
