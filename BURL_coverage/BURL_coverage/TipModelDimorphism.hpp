#ifndef TipModelDimorphism_hpp
#define TipModelDimorphism_hpp

#include "PhylogeneticModel.hpp"
#include "Eigen/Dense"
#include <map>
#include <string>
#include <vector>

class BURL;
class TipModelV2;

class TipModelDimorphism : public PhylogeneticModel{

    public:
                                                                            TipModelDimorphism(std::string tn, Eigen::MatrixXd d, BURL* m);
                                                                           ~TipModelDimorphism(void);
        const Eigen::VectorXd&                                              getTipMean(void);
        std::vector<std::string>                                            getParameterNames(void);
        std::vector<double>                                                 getParameterString(void);
        double                                                              lnLikelihood(void);
        double                                                              lnPriorProbability(void);
        void                                                                print(void);
        double                                                              update(void);
        void                                                                updateForAcceptance(void);
        void                                                                updateForRejection(void);

    private:
        void                                                                calculateTipMean(void);
        std::vector<TipModelV2*>                                            tipmodels;
        
        
};

#endif /* TipModelDimorphism_hpp */
