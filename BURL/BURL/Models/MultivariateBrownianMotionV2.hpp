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

/* Multivariate Brownian motion on a fixed tree, evaluated with independent contrasts.
 *
 *   Sigma | omega ~ InverseWishart(omega * psiBase, dof),   dof = numberOfTraits + 2
 *   omega         ~ Gamma(omegaPriorShape, rate = omegaPriorRate) */
class MultivariateBrownianMotionV2 : public Model{
    public:
                                                                            MultivariateBrownianMotionV2();
                                                                           ~MultivariateBrownianMotionV2(void);
        void                                                                addData(const std::vector<std::string>& rn, Eigen::MatrixXd* data, const Tree& tree);
        std::vector<std::string>                                            getParameterNames(void) override;
        std::vector<double>                                                 getParameterString(void) override;
        double                                                              lnLikelihood(void) override;
        double                                                              lnPriorProbability(void) override;
        void                                                                print(void) override;
        double                                                              update(void) override;
        void                                                                updateForAcceptance(void) override;
        void                                                                updateForRejection(void) override;

        // Hyper-prior on the inverse Wishart scale: omega ~ Gamma(shape a, rate b)
        static constexpr double                                             omegaPriorShape = 1.0;
        static constexpr double                                             omegaPriorRate  = 1.0;

    protected:
        //functions
        void                                                                instantiateIndependentContrasts(void);
        void                                                                populateObservedData(void);
        void                                                                refreshEvoFactorization(void);   // evoChol and evoLogDet from varianceCovarianceMatrix
        void                                                                refreshIWPosterior(void);
        void                                                                setOmega(double w);              // sets omega and everything derived from it
        void                                                                updateOmega(const Eigen::MatrixXd& sigmaCholLower); // Gibbs draw of omega | Sigma
        void                                                                updateVarianceCovarianceMatrix(void);               // Gibbs draw of Sigma | omega, contrasts
        
        // Tip data
        // indexed rowise by tip index-- tip 0 corresponds to row 0 etc.
        std::vector<Eigen::VectorXd>                                        nodeVals;
        std::vector<std::pair<int, double>>                                 modifiedBranches;
        std::vector<double>                                                 branchLength;
        std::vector<std::string>                                            originalDataRownames;
        std::vector<Node*>                                                  dpseq;
        Eigen::MatrixXd                                                     contrasts;
        Eigen::MatrixXd                                                     tipData;
        Eigen::MatrixXd                                                     contrastScatterMatrix;
        Eigen::MatrixXd                                                     varianceCovarianceMatrix;
        Eigen::MatrixXd                                                     evoChol;            // lower Cholesky factor of varianceCovarianceMatrix
        Eigen::MatrixXd                                                     psiBase;            // constant base scale matrix
        Eigen::MatrixXd                                                     psiBaseCholLower;
        Eigen::MatrixXd                                                     psiCholLower;       // lower Cholesky factor of omega * psiBase
        Eigen::MatrixXd                                                     psiN;
        Eigen::MatrixXd                                                     psiNCholLower;
        Eigen::MatrixXd                                                     bartlett;
        Eigen::MatrixXd                                                     sigmaScratch;
        Eigen::MatrixXd                                                     omegaScratch;
        Eigen::MatrixXd                                                     lnPScratch;
        Eigen::MatrixXd                                                     scratch;
        Eigen::LLT<Eigen::MatrixXd>                                         lltEvo;
        Eigen::LLT<Eigen::MatrixXd>                                         lltPsiN;
        Eigen::MatrixXd*                                                    originalData;
        ParameterTree*                                                      treeParam;
        Node*                                                               root;
        double                                                              cachedLnL;
        double                                                              cachedLnP;
        double                                                              dof;
        double                                                              log2Pi;
        double                                                              omega;
        double                                                              lnIWnormConstBase;  // normalizing constant for scale psiBase
        double                                                              lnIWnormConst;      // normalizing constant for scale omega * psiBase
        double                                                              evoLogDet;
        int                                                                 numContrasts;
        int                                                                 numberOfInternalNodes;
        int                                                                 numberOfNodes;
        int                                                                 numberOfTips;
        int                                                                 numberOfTraits;
};

#endif /* MultivariateBrownianMotionV2_hpp */
