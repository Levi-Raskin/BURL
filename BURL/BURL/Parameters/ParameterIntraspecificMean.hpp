#ifndef ParameterIntraspecificMean_hpp
#define ParameterIntraspecificMean_hpp

#include "Eigen/Dense"
#include "Parameter.hpp"
#include <string>
#include <vector>

// The species mean of one tip. It is drawn from its full conditional in BURL's sweep (setValue); this class only
// holds the current value and the previous one, which is restored if the draw is rejected.
class ParameterIntraspecificMean : public Parameter {

    public:
                                                        ParameterIntraspecificMean(double prob, std::string n, Eigen::MatrixXd* data);
        double                                          getAcceptanceRatio(void) { return 0.0; }
        bool                                            getAdaptiveProposalActive(void) { return false; }
        const Eigen::VectorXd&                          getValue(void) { return mean[0]; }
        double                                          lnProbability(void);
        void                                            print(void);
        void                                            setValue(const Eigen::VectorXd& v) { mean[0] = v; }
        double                                          update(void);
        void                                            updateForAcceptance(void);
        void                                            updateForRejection(void);

    private:
        std::vector<Eigen::VectorXd>                    mean;   // [0] current, [1] last accepted
};

#endif
