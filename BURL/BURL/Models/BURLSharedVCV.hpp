#ifndef BURLSharedVCV_hpp
#define BURLSharedVCV_hpp

#include "Models/BURL.hpp"
#include "Eigen/Dense"

#include <string>
#include <vector>

class ParameterIntraspecificMean;
class ParameterIntraspecificVarianceGibbs;
class Tree;

/* BURL with ONE intraspecific VCV, Sigma_w, shared by every taxon:
 *
 *   y_ij ~ MVN(mu_i, Sigma_w),   Sigma_w | omega_w, Psi0 ~ IW(omega_w * Psi0, p + 2),   omega_w ~ Gamma(a, a),   Psi0 ~ Wishart, with (Psi0, a) learned (IntraspecificHyperParameter)
 *
 * Everything else is BURL: the means mu_i follow Brownian motion on the tree with VCV Sigma_evo.
 *
 * Sigma_w | rest is conjugate: IW(omega_w Psi0 + sum_i sum_j (y_ij - mu_i)(y_ij - mu_i)', p + 2 + N), with N the number of
 * observations of all taxa that have more than one. That is the update BURL makes for one taxon, applied to the
 * residuals y_ij - mu_i of all taxa stacked together, so the shared VCV is an ordinary
 * ParameterIntraspecificVarianceGibbs on those residuals with its mean fixed at zero.
 *
 * Every tip keeps its own parameter object (it holds that tip's data moments and likelihood caches); after each draw
 * the shared VCV is copied into it. The shared VCV's prior is counted once, here, not once per tip.
 *
 * Taxa with a single observation keep their mean fixed at the observation, as in BURL; they say nothing about Sigma_w.
 *
 * The sweep is serial on purpose: one pooled draw replaces BURL's per-tip VCV draws, and there is nothing to spread
 * over threads. */
class BURLSharedVCV : public BURL{

    public:
                                                                                    BURLSharedVCV(Tree* backbone, const std::vector<std::string>& datRN, Eigen::MatrixXd* dat);
                                                                                   ~BURLSharedVCV(void);
        std::vector<std::string>                                                    getParameterNames(void) override;
        std::vector<double>                                                         getParameterString(void) override;
        double                                                                      lnPriorProbability(void) override;
        void                                                                        updateForAcceptance(void) override;
        void                                                                        updateForRejection(void) override;

    protected:
        void                                                                        drawTipBlock(void) override;   // BURL's sweep calls this where BURL draws the per-tip VCVs
        void                                                                        collectOmegaStatistics(void) override;

    protected:
        //functions
        void                                                                        refreshResiduals(void);
        //objects in order of memory footprint
        Eigen::MatrixXd                                                             pooledResiduals;    // y_ij - mu_i for every observation of every updatable tip
        std::vector<int>                                                            residualRowOffset;  // first row of each updatable tip in pooledResiduals
        ParameterIntraspecificVarianceGibbs*                                        sharedVariance;     // Sigma_w and omega_w
        ParameterIntraspecificMean*                                                 zeroMean;           // the pooled residuals have mean zero by construction
};

#endif
