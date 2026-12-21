#ifndef Probability_hpp
#define Probability_hpp

#ifndef PI
#    define PI 3.141592653589793
#endif

#include "Eigen/Dense"
#include <utility>
#include <vector>
class RandomVariable;

/* Cache for the spare variate produced by the polar method in Normal::rv().
   These are declared extern (defined once in Probability.cpp) so that every
   translation unit shares ONE instance per thread. Previously they were
   "thread_local static" in this header, which gave each .cpp file its own
   private copy.

   The cache is also tagged with the RandomVariable that produced it (inside
   Probability.cpp), so a spare variate is never handed to a different RNG.
   If you re-seed an RNG object, set availableNormalRv = false afterwards. */
extern thread_local bool   availableNormalRv;
extern thread_local double extraNormalRv;

/* Define PROBABILITY_LEGACY_RNG_STREAMS to restore the original (slower) draw
   algorithms for ChiSquare::rv, Geometric::rv and InverseWishart::rv(rng, psi, n),
   which makes realizations bit-for-bit identical to the old code (e.g. for
   regression tests). Without it these use faster algorithms with exactly the
   same distributions. */

namespace  Probability {

    /* Parameterizations used throughout:
         Gamma(alpha, beta)    : shape alpha, RATE beta (mean alpha/beta)
         Exponential(lambda)   : RATE lambda
         Normal::rv/cdf/pdf/lnPdf : VARIANCE sigma2  (note: not sigma)
         ChiSquare::quantile   : arguments are (prob, v)
         Beta::quantile        : arguments are (alpha, beta, prob)
       Density functions return 0 (or -inf for lnPdf) outside the support. */

    namespace Beta {
    
        double  pdf(double alpha, double beta, double x);
        double  lnPdf(double alpha, double beta, double x);
        double  rv(RandomVariable* rng, double a, double b);
        double  cdf(double alpha, double beta, double x);
        double  quantile(double alpha, double beta, double p);
    }

    namespace ChiSquare {
    
        double  pdf(double v, double x);
        double  lnPdf(double v, double x);
        double  rv(RandomVariable* rng, double v);
        double  cdf(double v, double x);
        double  quantile(double prob, double v);
    }
    
    namespace ChineseResturantTable {
        double lnEppf(double theta, const std::vector<int>& blockSizes); // exchangeable partition probability function
        double lnPdf(int k, int n, double theta); // support over k tables, n individuals seated, with concentration parameter theta
    }

    namespace Dirichlet {
    
        double  pdf(const std::vector<double> &a, const std::vector<double> &z);
        double  lnPdf(const std::vector<double> &a, const std::vector<double> &z);
        double  lnPdf(const Eigen::VectorXd &a, const Eigen::VectorXd &z);
        void    rv(RandomVariable* rng, const std::vector<double> &a, std::vector<double> &z);
        void    rv(RandomVariable* rng, const Eigen::VectorXd &a, Eigen::VectorXd &z);
    }

    namespace Gamma {
    
        double  pdf(double alpha, double beta, double x);
        double  lnPdf(double alpha, double beta, double x);
        double  rv(RandomVariable* rng, double alpha, double beta);
        double  cdf(double alpha, double beta, double x);
        double  quantile(double alpha, double beta, double p);   // new; inverse of cdf()
        void    discretization(std::vector<double> &catRate, double a, double b, int nCats, bool median);
    }
    
    namespace Geometric {
    
        /* P(N = n) = p^n (1 - p), n = 0, 1, 2, ...  (number of "successes" before the first failure) */
        int     rv(RandomVariable* rng, double p);
    }

    namespace Exponential {
    
        double  pdf(double lambda, double x);
        double  lnPdf(double lambda, double x);
        double  rv(RandomVariable* rng, double lambda);
        double  cdf(double lambda, double x);
    }

    namespace Normal {
    
        double  pdf(double mu, double sigma2, double x);
        double  lnPdf(double mu, double sigma2, double x);
        double  rv(RandomVariable* rng) ;
        double  rv(RandomVariable* rng, double mu, double sigma2) ;
        double  cdf(double mu, double sigma2, double x);
        double  invCdf(double mu, double sigma2, double scope);
        double  invCdfStandardNormal(double scope);
        double  quantile(double mu, double sigma2, double p);
    }
    
    namespace TruncatedNormal {
        
        double  lnPdf(double x, double mu, double sigma, double lower, double upper);
        double  rv(RandomVariable* rng, double mu, double sigma, double lower, double upper) ;
    }

    namespace Uniform {
    
        double  pdf(double low, double high, double x);
        double  lnPdf(double low, double high, double x);
        double  rv(RandomVariable* rng, double low, double high);
        double  cdf(double low, double high, double x);
    }
    
    namespace MultivariateT{
        /* dat and u may be p x 1 or 1 x p; scale is the p x p scale matrix (not the covariance). */
        double          lnPdf(const Eigen::MatrixXd* dat, const Eigen::MatrixXd* u, const Eigen::MatrixXd* scale, double dof);
    }

    namespace MultivariateNormal{
        std::vector<double> rv(RandomVariable* rng, const std::vector<double>& u, const Eigen::MatrixXd* VCV);
        Eigen::VectorXd rv(RandomVariable* rng, const Eigen::VectorXd& u, const Eigen::MatrixXd* VCV);
        Eigen::VectorXd rv(RandomVariable* rng, const Eigen::VectorXd& u, const Eigen::MatrixXd& VCV);
        /* out and means must be distinct objects; vcvCholLower is the lower Cholesky factor of the covariance. */
        void            rv(RandomVariable* rng,
                            Eigen::VectorXd& out,
                            const Eigen::VectorXd& means,
                            const Eigen::MatrixXd& vcvCholLower);
        double          lnPdf(const Eigen::MatrixXd* vec, const Eigen::MatrixXd* distribVec, const Eigen::MatrixXd* VCV);
        double          lnPdf(const Eigen::VectorXd* vec, const Eigen::VectorXd* u, const Eigen::MatrixXd* VCV);
        double          lnPrecisionMatrixPdf(const Eigen::VectorXd* vec, const Eigen::VectorXd* u, const Eigen::MatrixXd* VCVInv);
        std::pair<Eigen::MatrixXd, Eigen::MatrixXd> productMVN(const Eigen::MatrixXd& mean0, const Eigen::MatrixXd& var0, const Eigen::MatrixXd& mean1, const Eigen::MatrixXd& var1);
    }
    
    namespace Wishart{
        Eigen::MatrixXd rv(RandomVariable* rng, const Eigen::MatrixXd* V, double n);
        double          lnPdf(const Eigen::MatrixXd* support, const Eigen::MatrixXd* scale, double dof);
    }
    
    namespace InverseWishart{
        Eigen::MatrixXd rv(RandomVariable* rng, const Eigen::MatrixXd& psi, double n);
        /* out must already be p x p; psiInvCholLower is the lower Cholesky factor of psi^-1 (NOT of psi). */
        void            rv(RandomVariable* rng,
                            Eigen::MatrixXd& out,
                            const Eigen::MatrixXd& psiInvCholLower,
                            double n);            
        Eigen::MatrixXd rv(RandomVariable* rng, const Eigen::MatrixXd* psi, double n);
        double          lnPdf(const Eigen::MatrixXd& x, const Eigen::MatrixXd& psi, double v);
        double          lnPdf(const Eigen::MatrixXd* support, const Eigen::MatrixXd* scale, double dof);
        void            bartlettFactor(RandomVariable* rng, Eigen::MatrixXd& A, double dof);
        /* scaleCholLower is the lower Cholesky factor of psi (the scale matrix itself). */
        void            rvFromBartlett(Eigen::MatrixXd& out, Eigen::MatrixXd& scratch, const Eigen::MatrixXd& scaleCholLower, const Eigen::MatrixXd& A);
        double          lnNormalizingConstant(const Eigen::MatrixXd& psi, double dof);
        double          lnPdfFromCholesky(const Eigen::MatrixXd& xCholLower, double xLogDet, const Eigen::MatrixXd& psiCholLower, double dof, double lnNormConst, Eigen::MatrixXd& scratch);

    }
    
    namespace LKJ{
        /* support must be a correlation matrix; returns -inf if it is not positive definite. */
        double          lnPdf(const Eigen::MatrixXd* support, double shape);
    }
    
    namespace Helper {
        
        double              beta(double a, double b);
        double              chebyshevEval(double x, const double *a, const int n);
        double              epsilon(void);
        double              gamma(double x);
        bool                isFinite(double x);
        double              lnFactorial(int n);
        double              lnBeta(double a, double b);
        double              lnGamma(double a);
        double              lnGammacor(double x);
        /* Regularized lower incomplete beta I_x(a,b). Returns NaN for a <= 0 or b <= 0. */
        double              incompleteBeta(double a, double b, double x);
        /* Regularized lower incomplete gamma P(alpha, x); pass lnGamma(alpha) as LnGamma_alpha.
           Returns 0 for x <= 0 and NaN for alpha <= 0. */
        double              incompleteGamma(double x, double alpha, double LnGamma_alpha);
        double              logAddExp(double a, double b); // log(exp(a) + exp(b)); for log-sum-exp trick
        double              lnStirlingNumber(unsigned long long n, unsigned long long k);
        void                normalize(std::vector<double>& vec);
        double              pointNormal(double prob);
        double              rndGamma(RandomVariable* rng, double s);
        double              rndGamma1(RandomVariable* rng, double s);
        double              rndGamma2(RandomVariable* rng, double s);
        int                 sampleFromLogWeights(const std::vector<double>& logWeights, RandomVariable& rng);
    }
}

#endif
