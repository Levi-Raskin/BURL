#ifndef TipModelInterface_hpp
#define TipModelInterface_hpp

#include "Model.hpp"
#include "Eigen/Dense"

class ParameterIntraspecificVarianceGibbs;
class RandomVariable;

class TipModelInterface : public Model{

    public:
        virtual                                                            ~TipModelInterface(void) {}
        virtual const Eigen::VectorXd&                                      getTipMean(void) = 0;

        // ---- interface used by BURL ------------------------------------
        virtual bool                                                        hasIntraspecificParameters(void) const = 0;
        virtual bool                                                        hasWithinTipMoves(void) const = 0;

        // ---- joint mean Gibbs sweep -------------------------------------
        virtual void                                                        setMean(const Eigen::VectorXd& m) = 0;
        virtual void                                                        commitMeanDraw(void) = 0;
        virtual void                                                        revertMeanDraw(void) = 0;
        virtual int                                                         getNumObservations(void) const = 0;
        virtual const Eigen::VectorXd&                                      getDataMean(void) = 0;
        virtual const Eigen::MatrixXd&                                      getVarianceCholeskyLower(void) = 0;
        virtual const Eigen::MatrixXd&                                      getVarianceInverse(void) = 0;  // cached until the VCV changes

        // ---- joint (optionally parallel) VCV sweep ----------------------
        virtual void                                                        drawVarianceBartlett(RandomVariable* rng) = 0;
        virtual void                                                        completeVarianceDraw(void) = 0;
        virtual void                                                        drawOmega(void) = 0;        // omega_i | Sigma_i
        virtual double                                                      getOmega(void) = 0;
        virtual void                                                        commitVarianceDraw(void) = 0;
        virtual void                                                        revertVarianceDraw(void) = 0;

        // ---- one VCV shared by all tips (BURLSharedVCV) -----------------
        virtual void                                                        adoptVariance(ParameterIntraspecificVarianceGibbs& shared) = 0; // copy the shared VCV into this tip
        virtual const Eigen::MatrixXd&                                      getCompleteData(void) = 0;  // the observations, with imputed values filled in
        virtual void                                                        setReportsVariance(bool b) = 0; // false: the model reports the VCV and omega once, not per tip
};

#endif /* TipModelInterface_hpp */
