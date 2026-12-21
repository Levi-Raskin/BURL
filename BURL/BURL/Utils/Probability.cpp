#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include "Eigen/Dense"
#include "Msg.hpp"
#include "Probability.hpp"
#include "RandomVariable.hpp"

/* Shared (per-thread) cache for Normal::rv(); declared extern in Probability.hpp. */
thread_local bool   availableNormalRv = false;
thread_local double extraNormalRv     = 0.0;

namespace {

    /* ------------------------------------------------------------------ */
    /*  constants                                                          */
    /* ------------------------------------------------------------------ */
    constexpr double kPi        = 3.14159265358979323846;
    constexpr double kLn2       = 0.693147180559945309417;
    constexpr double kLnPi      = 1.14472988584940017414;
    constexpr double kLnSqrt2Pi = 0.918938533204672741780329736406;
    constexpr double kLnSqrtPid2= 0.225791352644727432363097614947;   // ln(sqrt(pi/2))
    constexpr double kSqrt2Pi   = 2.50662827463100050242;
    constexpr double kInvSqrt2  = 0.707106781186547524401;
    constexpr double kInf       = std::numeric_limits<double>::infinity();
    constexpr double kNaN       = std::numeric_limits<double>::quiet_NaN();
    constexpr double kEps       = std::numeric_limits<double>::epsilon();
    constexpr double kTiny      = 1.0e-300;                           // floor used by the modified Lentz algorithm

    /* RandomVariable that produced the cached normal variate (see Normal::rv). */
    thread_local const RandomVariable* normalCacheOwner = nullptr;

    /* ------------------------------------------------------------------ */
    /*  small scalar helpers                                               */
    /* ------------------------------------------------------------------ */

    /* uniform on the OPEN interval (0,1); safe to take log() of the result or of 1 - result */
    inline double uniformOpen(RandomVariable* rng) {
        double u;
        do { u = rng->uniformRv(); } while (u <= 0.0 || u >= 1.0);
        return u;
    }

    /* c * log(x) with the convention 0 * log(0) = 0 (needed for density values on the boundary) */
    inline double xlogy(double c, double x) { return (c == 0.0) ? 0.0 : c * std::log(x); }

    /* c * log1p(x) with the convention 0 * log1p(-1) = 0 */
    inline double xlog1py(double c, double x) { return (c == 0.0) ? 0.0 : c * std::log1p(x); }

    /* log(1 - exp(d)) for d <= 0, without cancellation */
    inline double log1mexp(double d) {
        return (d > -kLn2) ? std::log(-std::expm1(d)) : std::log1p(-std::exp(d));
    }

    /* ------------------------------------------------------------------ */
    /*  standard normal helpers (accurate in both tails)                   */
    /* ------------------------------------------------------------------ */

    inline double stdNormalCdf(double z) { return 0.5 * std::erfc(-z * kInvSqrt2); }

    /* log of the standard normal cdf, accurate for all z (including z << -38 where Phi underflows) */
    double lnStdNormalCdf(double z) {
        if (z > 0.0)
            return std::log1p(-0.5 * std::erfc(z * kInvSqrt2));
        if (z > -20.0)
            return std::log(0.5 * std::erfc(-z * kInvSqrt2));
        /* asymptotic series  Phi(z) ~ phi(z)/|z| * (1 - 1/z^2 + 3/z^4 - 15/z^6 + 105/z^8 - 945/z^10) */
        const double z2 = z * z;
        const double t  = 1.0 / z2;
        const double s  = 1.0 - t * (1.0 - 3.0 * t * (1.0 - 5.0 * t * (1.0 - 7.0 * t * (1.0 - 9.0 * t))));
        return -0.5 * z2 - kLnSqrt2Pi - std::log(-z) + std::log(s);
    }

    /* log( Phi(b) - Phi(a) ) for a < b, computed on whichever side avoids cancellation */
    double lnNormalMass(double a, double b) {
        if (!(a < b)) return -kInf;
        if (a >= 0.0) {                                   /* upper tail: mirror */
            const double hi = lnStdNormalCdf(-a), lo = lnStdNormalCdf(-b);
            return hi + log1mexp(lo - hi);
        }
        if (b <= 0.0) {                                   /* lower tail */
            const double hi = lnStdNormalCdf(b), lo = lnStdNormalCdf(a);
            return hi + log1mexp(lo - hi);
        }
        /* a < 0 < b: erf has opposite signs, so this is a sum of positive terms (no cancellation) */
        return std::log(0.5 * (std::erf(b * kInvSqrt2) - std::erf(a * kInvSqrt2)));
    }

    /* N(0,1) restricted to [lo, hi], 0 < lo < hi <= inf, intended for lo > ~35 where inversion underflows.
       Exponential rejection sampler of Robert (1995), with a uniform proposal for very narrow intervals. */
    double stdNormalTailRv(RandomVariable* rng, double lo, double hi) {
        const double alpha  = 0.5 * (lo + std::sqrt(lo * lo + 4.0));
        const bool   narrow = (hi - lo) * alpha < 1.0;
        for (;;) {
            double z, rho;
            if (narrow) {
                z   = lo + (hi - lo) * uniformOpen(rng);
                rho = std::exp(0.5 * (lo * lo - z * z));
            } else {
                z = lo - std::log(uniformOpen(rng)) / alpha;
                if (z > hi) continue;
                const double d = z - alpha;
                rho = std::exp(-0.5 * d * d);
            }
            if (uniformOpen(rng) <= rho) return z;
        }
    }

    /* ------------------------------------------------------------------ */
    /*  regularized incomplete gamma / beta (full double precision)        */
    /* ------------------------------------------------------------------ */

    /* P(a,x) and Q(a,x) = 1 - P(a,x). The smaller of the two is computed directly (series for x < a+1,
       modified-Lentz continued fraction otherwise), so tail probabilities keep their relative accuracy. */
    void gammaPQ(double a, double x, double lnGa, double& P, double& Q) {
        if (!(x > 0.0)) { P = 0.0; Q = 1.0; return; }
        if (x == kInf)  { P = 1.0; Q = 0.0; return; }
        const int maxIt = 1000 + (int)std::min(1.0e6, 40.0 * std::sqrt(a));
        const double lnFront = a * std::log(x) - x - lnGa;
        if (x < a + 1.0) {
            double ap = a, del = 1.0 / a, sum = del;
            for (int n = 0; n < maxIt; ++n) {
                ap  += 1.0;
                del *= x / ap;
                sum += del;
                if (std::fabs(del) < std::fabs(sum) * kEps) break;
            }
            P = std::min(1.0, sum * std::exp(lnFront));
            Q = 1.0 - P;
        } else {
            double b = x + 1.0 - a;
            double c = 1.0 / kTiny;
            double d = 1.0 / b;
            double h = d;
            for (int i = 1; i <= maxIt; ++i) {
                const double an = -i * (i - a);
                b += 2.0;
                d = an * d + b;  if (std::fabs(d) < kTiny) d = kTiny;
                c = b + an / c;  if (std::fabs(c) < kTiny) c = kTiny;
                d = 1.0 / d;
                const double del = d * c;
                h *= del;
                if (std::fabs(del - 1.0) < kEps) break;
            }
            Q = std::min(1.0, std::exp(lnFront) * h);
            P = 1.0 - Q;
        }
    }

    /* continued fraction for the incomplete beta function (modified Lentz) */
    double betaCF(double a, double b, double x) {
        const double qab = a + b, qap = a + 1.0, qam = a - 1.0;
        const int maxIt = 1000 + (int)std::min(1.0e6, 40.0 * std::sqrt(std::max(a, b)));
        double c = 1.0;
        double d = 1.0 - qab * x / qap;
        if (std::fabs(d) < kTiny) d = kTiny;
        d = 1.0 / d;
        double h = d;
        for (int m = 1; m <= maxIt; ++m) {
            const int m2 = 2 * m;
            double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
            d = 1.0 + aa * d;  if (std::fabs(d) < kTiny) d = kTiny;
            c = 1.0 + aa / c;  if (std::fabs(c) < kTiny) c = kTiny;
            d = 1.0 / d;
            h *= d * c;
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
            d = 1.0 + aa * d;  if (std::fabs(d) < kTiny) d = kTiny;
            c = 1.0 + aa / c;  if (std::fabs(c) < kTiny) c = kTiny;
            d = 1.0 / d;
            const double del = d * c;
            h *= del;
            if (std::fabs(del - 1.0) < kEps) break;
        }
        return h;
    }

    /* I = I_x(a,b) and Ic = 1 - I, with the smaller one computed directly. lnB = ln B(a,b). */
    void betaPQ(double a, double b, double x, double lnB, double& I, double& Ic) {
        if (!(x > 0.0)) { I = 0.0; Ic = 1.0; return; }
        if (!(x < 1.0)) { I = 1.0; Ic = 0.0; return; }
        const double front = std::exp(a * std::log(x) + b * std::log1p(-x) - lnB);
        if (x < (a + 1.0) / (a + b + 2.0)) {
            I  = std::min(1.0, front * betaCF(a, b, x) / a);
            Ic = 1.0 - I;
        } else {
            Ic = std::min(1.0, front * betaCF(b, a, 1.0 - x) / b);
            I  = 1.0 - Ic;
        }
    }

    /* ------------------------------------------------------------------ */
    /*  quantile solvers: safeguarded Newton iteration on y = ln(x)         */
    /* ------------------------------------------------------------------ */

    /* Solves P(a, x) = p for a Gamma(a, rate 1) variate. For p > 1/2 the upper tail Q = 1 - p is
       solved instead (1 - p is exact there), which keeps the accuracy of the right tail. */
    double gammaQuantileStd(double a, double p) {
        if (!(a > 0.0) || !(p >= 0.0 && p <= 1.0)) return kNaN;
        if (p == 0.0) return 0.0;
        if (p == 1.0) return kInf;

        const double lnGa  = Probability::Helper::lnGamma(a);
        const bool   upper = (p > 0.5);
        const double t     = upper ? (1.0 - p) : p;
        const double lnT   = std::log(t);

        /* starting value: Wilson-Hilferty for a >= 1, otherwise small-x / large-x asymptotics */
        double x = kNaN;
        if (a >= 1.0) {
            const double z = Probability::Normal::invCdfStandardNormal(p);
            const double w = 1.0 - 1.0 / (9.0 * a) + z / (3.0 * std::sqrt(a));
            x = a * w * w * w;
        }
        if (!(x > 0.0) || !std::isfinite(x))
            x = upper ? std::max(-lnT, 1.0e-3) : std::exp((lnT + lnGa + std::log(a)) / a);
        if (!(x > kTiny)) x = kTiny;
        if (!(x < 1.0e300)) x = 1.0e300;

        double y = std::log(x), ylo = -kInf, yhi = kInf;
        for (int it = 0; it < 300; ++it) {
            x = std::exp(y);
            double P, Q;
            gammaPQ(a, x, lnGa, P, Q);
            const double tail = upper ? Q : P;
            const double f    = upper ? (t - Q) : (P - t);        /* increasing in y */
            if (f == 0.0) break;
            if (f > 0.0) yhi = y; else ylo = y;

            double dy = kNaN;
            if (tail > 0.0) {
                const double s = std::exp((a - 1.0) * y - x - lnGa + y);   /* x * pdf(x) */
                if (s > 0.0 && std::isfinite(s)) {
                    const double g = std::log(tail) - lnT;
                    dy = upper ? g * Q / s : -g * P / s;
                }
            }
            double yn = std::isfinite(dy) ? y + std::max(-20.0, std::min(20.0, dy)) : kNaN;
            if (!(yn > ylo && yn < yhi)) {                                  /* unusable Newton step */
                if (std::isfinite(ylo) && std::isfinite(yhi)) yn = 0.5 * (ylo + yhi);
                else if (std::isfinite(ylo))                  yn = y + std::max(1.0, std::fabs(y));
                else                                          yn = y - std::max(1.0, std::fabs(y));
            }
            const bool done = std::fabs(yn - y) <= 1.0e-14 * std::max(1.0, std::fabs(y));
            y = yn;
            if (done) break;
        }
        return std::exp(y);
    }

    /* Solves I_x(a,b) = t for 0 < t <= 1/2. */
    double betaQuantileLower(double a, double b, double t, double lnB) {
        const double lnT = std::log(t);
        double x = (a > 1.0 && b > 1.0) ? a / (a + b)
                                        : std::exp((lnT + std::log(a) + lnB) / a);   /* I ~ x^a / (a B) for small x */
        if (!(x > kTiny)) x = kTiny;
        if (!(x < 1.0))   x = 0.5;

        double y = std::log(x), ylo = -kInf, yhi = 0.0;
        for (int it = 0; it < 300; ++it) {
            x = std::exp(y);
            double I, Ic;
            betaPQ(a, b, x, lnB, I, Ic);
            const double f = I - t;
            if (f == 0.0) break;
            if (f > 0.0) yhi = y; else ylo = y;

            double dy = kNaN;
            if (I > 0.0) {
                const double s = std::exp((a - 1.0) * y + (b - 1.0) * std::log1p(-x) - lnB + y);   /* x * pdf(x) */
                if (s > 0.0 && std::isfinite(s))
                    dy = -(std::log(I) - lnT) * I / s;
            }
            double yn = std::isfinite(dy) ? y + std::max(-20.0, std::min(20.0, dy)) : kNaN;
            if (!(yn > ylo && yn < yhi)) {
                if (std::isfinite(ylo)) yn = 0.5 * (ylo + yhi);
                else                    yn = y - std::max(1.0, std::fabs(y));
            }
            const bool done = std::fabs(yn - y) <= 1.0e-14 * std::max(1.0, std::fabs(y));
            y = yn;
            if (done) break;
        }
        return std::exp(y);
    }

    /* ------------------------------------------------------------------ */
    /*  linear algebra helpers                                             */
    /* ------------------------------------------------------------------ */

    /* n x 1 or 1 x n matrix -> column vector */
    Eigen::VectorXd toColumn(const Eigen::MatrixXd& m, const char* what) {
        if (m.cols() == 1) return m.col(0);
        if (m.rows() == 1) return m.row(0).transpose();
        Msg::error(std::string(what) + " must be a vector (n x 1 or 1 x n)");
        return Eigen::VectorXd();
    }

    /* v <- L v for lower-triangular L, in place and without a temporary. Only the lower triangle of L is read. */
    inline void lowerTriMulInPlace(const Eigen::MatrixXd& L, Eigen::VectorXd& v) {
        for (Eigen::Index i = v.size() - 1; i >= 0; --i)
            v(i) = L.row(i).head(i + 1).dot(v.head(i + 1));
    }

    /* Cholesky factorization of a covariance matrix; throws std::invalid_argument if it is not positive definite. */
    Eigen::LLT<Eigen::MatrixXd> cholOrThrow(const Eigen::MatrixXd& V) {
        if (V.rows() != V.cols())
            throw std::invalid_argument("vcv must be a square matrix");
        Eigen::LLT<Eigen::MatrixXd> llt(V);
        if (llt.info() != Eigen::Success)
            throw std::invalid_argument("vcv apparently not pos def");
        return llt;
    }

    inline double lnDetFromLLT(const Eigen::LLT<Eigen::MatrixXd>& llt) {
        return 2.0 * llt.matrixLLT().diagonal().array().log().sum();
    }

    /* ln of the multivariate gamma function Gamma_p(a) */
    double lnMultiGamma(int p, double a) {
        double res = 0.25 * p * (p - 1.0) * kLnPi;
        for (int j = 1; j <= p; ++j)
            res += Probability::Helper::lnGamma(a + 0.5 * (1.0 - j));
        return res;
    }

    /* log density of N(mu, Sigma) at x, via a Cholesky factorization (no explicit inverse or determinant) */
    double mvnLnPdfCore(const Eigen::VectorXd& x, const Eigen::VectorXd& mu, const Eigen::MatrixXd& Sigma) {
        const Eigen::Index n = Sigma.rows();
        if (Sigma.cols() != n || x.size() != n || mu.size() != n)
            Msg::error("MVN lnPdf: dimensions of x, mean and vcv do not agree");
        Eigen::LLT<Eigen::MatrixXd> llt(Sigma);
        if (llt.info() != Eigen::Success)
            Msg::error("MVN lnPdf: non positive definite VCV");
        Eigen::VectorXd d = x - mu;
        llt.matrixL().solveInPlace(d);                         /* d = L^-1 (x - mu) */
        return -0.5 * (n * std::log(2.0 * kPi) + lnDetFromLLT(llt) + d.squaredNorm());
    }

}   // anonymous namespace

#pragma mark - Beta

double Probability::Beta::rv(RandomVariable* rng, double a, double b) {

    const double z0  = Probability::Helper::rndGamma( rng, a );
    const double z1  = Probability::Helper::rndGamma( rng, b );
    const double sum = z0 + z1;
    if (sum > 0.0)
        return z0 / sum;
    /* both gamma draws underflowed (tiny shape parameters). In that limit the beta distribution
       collapses onto {0,1} with P(X = 1) = a / (a + b), so draw from that instead of returning 0/0. */
    return ( rng->uniformRv() * (a + b) < a ) ? 1.0 : 0.0;
}

double Probability::Beta::pdf(double a, double b, double x) {

    return std::exp( Probability::Beta::lnPdf(a, b, x) );
}

double Probability::Beta::lnPdf(double a, double b, double x) {

    if ( x < 0.0 || x > 1.0 )
        return -kInf;
    return xlogy(a - 1.0, x) + xlog1py(b - 1.0, -x) - Probability::Helper::lnBeta(a, b);
}

double Probability::Beta::cdf(double a, double b, double x) {

    if ( x <= 0.0 )
        return 0.0;
    else if ( x < 1.0 )
        return Probability::Helper::incompleteBeta(a, b, x);
    return 1.0;
}

double Probability::Beta::quantile(double a, double b, double p) {

    if ( !(a > 0.0 && b > 0.0) || !(p >= 0.0 && p <= 1.0) )
        return kNaN;
    if (p == 0.0)
        return 0.0;
    if (p == 1.0)
        return 1.0;
    const double lnB = Probability::Helper::lnBeta(a, b);
    if (p <= 0.5)
        return betaQuantileLower(a, b, p, lnB);
    /* use the symmetry I_x(a,b) = 1 - I_{1-x}(b,a) so the iteration always works on the small tail */
    return 1.0 - betaQuantileLower(b, a, 1.0 - p, lnB);
}

#pragma mark - Chi Square

double Probability::ChiSquare::rv(RandomVariable* rng, double v) {

#ifdef PROBABILITY_LEGACY_RNG_STREAMS
    /* original algorithm: sum of v squared standard normals (O(v) normal draws) */
    int n = (int)(v);
    if ( (double)(n) == v && n <= 100 )
        {
        double x2 = 0.0;
        for (int i=0; i<n; i++)
            {
            double x = Probability::Normal::rv(rng);
            x2 += x * x;
            }
        return x2;
        }
#endif
    /* chi-square(v) is Gamma(shape v/2, rate 1/2): one O(1) draw regardless of v */
    return Probability::Gamma::rv(rng, 0.5 * v, 0.5);
}

double Probability::ChiSquare::pdf(double v, double x) {

    return std::exp( Probability::ChiSquare::lnPdf(v, x) );
}

double Probability::ChiSquare::cdf(double v, double x) {

    return Probability::Gamma::cdf( 0.5 * v, 0.5, x );
}

double Probability::ChiSquare::lnPdf(double v, double x) {

    if ( x < 0.0 )
        return -kInf;
    const double b = 0.5 * v;
    return -(b * kLn2 + Probability::Helper::lnGamma(b)) + xlogy(b - 1.0, x) - 0.5 * x;
}

double Probability::ChiSquare::quantile(double prob, double v) {

    /* Returns NaN for v <= 0 or prob outside [0,1] (the old implementation returned -1 and was
       limited to 2e-6 <= prob <= 1 - 2e-6). */
    return Probability::Gamma::quantile( 0.5 * v, 0.5, prob );
}

#pragma mark - Chinese Resturant Table

double Probability::ChineseResturantTable::lnEppf(double theta, const std::vector<int>& blockSizes){
    if(!(theta > 0))
        Msg::error("theta needs to be > 0; curr. value: " + std::to_string(theta));
    int n = 0, k = 0;
    double lnp = 0.0;
    for(int s : blockSizes){
        if(s < 1) continue;                              // empty partition
        n += s;
        k++;
        lnp += Probability::Helper::lnGamma((double)s);  // ln (s-1)!
    }
    if(n < 1)
        Msg::error("no individuals seated");
    return lnp + k * std::log(theta)
               + Probability::Helper::lnGamma(theta)
               - Probability::Helper::lnGamma(n + theta);
}

double Probability::ChineseResturantTable::lnPdf(int k, int n, double theta){
    if(!(theta > 0))
        Msg::error("theta needs to be > 0; curr. value: " + std::to_string(theta));
    if(n < 1)
        Msg::error("n needs to be >= 1; curr. value: " + std::to_string(n));
    if(k < 1 || k > n)
        Msg::error("k needs to be >= 1 and <= n; curr. value: " + std::to_string(k));

    /* P(K = k) = c(n,k) theta^k Gamma(theta) / Gamma(theta + n), c = unsigned Stirling number of the first kind */
    double lngTheta = Probability::Helper::lnGamma(theta);
    double lngNTheta = Probability::Helper::lnGamma(n + theta);
    double lnStirling = Probability::Helper::lnStirlingNumber(n, k);
    double kTheta = k * std::log(theta);
    
    return lngTheta - lngNTheta + lnStirling + kTheta;
}

#pragma mark - Dirichlet

double Probability::Dirichlet::pdf(const std::vector<double> &a, const std::vector<double> &z) {
    
    double zSum = 0.0;
    for (size_t i=0; i<z.size(); i++)
        zSum += z[i];
    if ( std::fabs( zSum - 1.0 ) > 0.0001 )
        Msg::error("Dirichlet::pdf: the elements of z must sum to 1");
    return std::exp( Probability::Dirichlet::lnPdf(a, z) );
}

double Probability::Dirichlet::lnPdf(const std::vector<double> &a, const std::vector<double> &z) {

    const size_t n = a.size();
    if (z.size() != n)
        Msg::error("Dirichlet::lnPdf: a and z must have the same length");
    double alpha0 = 0.0, lnP = 0.0;
    for (size_t i=0; i<n; i++)
        {
        if (z[i] < 0.0)
            return -kInf;
        alpha0 += a[i];
        lnP += xlogy(a[i] - 1.0, z[i]) - Probability::Helper::lnGamma(a[i]);
        }
    return lnP + Probability::Helper::lnGamma(alpha0);
}

double Probability::Dirichlet::lnPdf(const Eigen::VectorXd &a, const Eigen::VectorXd &z){

    const Eigen::Index n = a.size();
    if (z.size() != n)
        Msg::error("Dirichlet::lnPdf: a and z must have the same length");
    double alpha0 = 0.0, lnP = 0.0;
    for (Eigen::Index i=0; i<n; i++)
        {
        if (z(i) < 0.0)
            return -kInf;
        alpha0 += a(i);
        lnP += xlogy(a(i) - 1.0, z(i)) - Probability::Helper::lnGamma(a(i));
        }
    return lnP + Probability::Helper::lnGamma(alpha0);
}

void Probability::Dirichlet::rv(RandomVariable* rng, const std::vector<double> &a, std::vector<double> &z) {

    const size_t n = a.size();
    if (z.size() != n)
        z.resize(n);
    double sum = 0.0;
    for(size_t i=0; i<n; i++)
        {
        z[i] = Probability::Helper::rndGamma(rng, a[i]);
        sum += z[i];
        }
    if (sum > 0.0)
        {
        for(size_t i=0; i<n; i++)
            z[i] /= sum;
        }
    else if (n > 0)
        {
        /* every gamma draw underflowed (all alpha tiny): the limit is a vertex of the simplex,
           chosen with probability a[i] / sum(a) */
        double alpha0 = 0.0;
        for(size_t i=0; i<n; i++)
            alpha0 += a[i];
        double u = rng->uniformRv() * alpha0, cum = 0.0;
        size_t pick = n - 1;
        for(size_t i=0; i<n; i++)
            {
            cum += a[i];
            if (u < cum) { pick = i; break; }
            }
        for(size_t i=0; i<n; i++)
            z[i] = (i == pick) ? 1.0 : 0.0;
        }
}

void Probability::Dirichlet::rv(RandomVariable* rng, const Eigen::VectorXd &a, Eigen::VectorXd &z){

    const Eigen::Index n = a.size();
    if (z.size() != n)
        z.resize(n);
    double sum = 0.0;
    for(Eigen::Index i=0; i<n; i++)
        {
        z(i) = Probability::Helper::rndGamma(rng, a(i));
        sum += z(i);
        }
    if (sum > 0.0)
        {
        z /= sum;
        }
    else if (n > 0)
        {
        double alpha0 = a.sum();
        double u = rng->uniformRv() * alpha0, cum = 0.0;
        Eigen::Index pick = n - 1;
        for(Eigen::Index i=0; i<n; i++)
            {
            cum += a(i);
            if (u < cum) { pick = i; break; }
            }
        z.setZero();
        z(pick) = 1.0;
        }
}

#pragma mark - Exponential

double  Probability::Exponential::pdf(double lambda, double x) {

    return (x < 0.0) ? 0.0 : lambda * std::exp(-lambda*x);
}

double  Probability::Exponential::lnPdf(double lambda, double x) {

    return (x < 0.0) ? -kInf : std::log(lambda) - lambda * x;
}

double  Probability::Exponential::rv(RandomVariable* rng, double lambda) {

    return -std::log( uniformOpen(rng) ) / lambda;
}

double  Probability::Exponential::cdf(double lambda, double x) {

    return (x <= 0.0) ? 0.0 : -std::expm1(-lambda*x);
}

#pragma mark - Gamma

double  Probability::Gamma::pdf(double alpha, double beta, double x) {

    return std::exp( Probability::Gamma::lnPdf(alpha, beta, x) );
}

double  Probability::Gamma::lnPdf(double alpha, double beta, double x) {

    /* shape alpha, rate beta */
    if (x < 0.0)
        return -kInf;
    return alpha * std::log(beta) - Probability::Helper::lnGamma(alpha) + xlogy(alpha - 1.0, x) - x * beta;
}

double  Probability::Gamma::rv(RandomVariable* rng, double alpha, double beta) {

    return (Probability::Helper::rndGamma(rng, alpha) / beta);
}

double  Probability::Gamma::cdf(double alpha, double beta, double x) {

    if (x <= 0.0)
        return 0.0;
    return Probability::Helper::incompleteGamma(beta*x, alpha, Probability::Helper::lnGamma(alpha));
}

double  Probability::Gamma::quantile(double alpha, double beta, double p) {

    if (!(beta > 0.0))
        return kNaN;
    return gammaQuantileStd(alpha, p) / beta;
}

void Probability::Gamma::discretization(std::vector<double> &catRate, double a, double b, int nCats, bool median) {

    if (nCats < 1)
        Msg::error("Gamma::discretization needs at least one category");
    const double factor = a / b * nCats;
 
    if ((int)catRate.size() != nCats)
        catRate.resize(nCats);

    if (median)
        {
        /* the median value for each category is used to represent all of the values
           in that category */
        for (int i=0; i<nCats; i++)
            catRate[i] = Probability::Gamma::quantile(a, b, (2.0 * i + 1.0) / (2.0 * nCats));
        double t = 0.0;
        for (int i=0; i<nCats; i++)
            t += catRate[i];
        for (int i=0; i<nCats; i++)
            catRate[i] *= factor / t;
        }
    else
        {
        /* the mean value for each category is used to represent all of the values
           in that category */
        /* calculate the points in the gamma distribution */
        for (int i=0; i<nCats-1; i++)
            catRate[i] = Probability::Gamma::quantile(a, b, (i + 1.0) / nCats);
        /* calculate the cumulative values: int_0^z x f(x;a,b) dx = (a/b) P(a+1, b z) */
        const double lnGammaValue = Probability::Helper::lnGamma(a + 1.0);
        for (int i=0; i<nCats-1; i++)
            catRate[i] = Probability::Helper::incompleteGamma(catRate[i] * b, a + 1.0, lnGammaValue);
        catRate[nCats-1] = 1.0;
        /* calculate the relative values and rescale */
        for (int i=nCats-1; i>0; i--)
            {
            catRate[i] -= catRate[i-1];
            catRate[i] *= factor;
            }
        catRate[0] *= factor;
        }
}

#pragma mark - Geometric

int Probability::Geometric::rv(RandomVariable* rng, double p) {

    /* P(N = n) = p^n (1 - p). Note p = 1 would never terminate in the old implementation. */
    if (!(p >= 0.0 && p < 1.0))
        Msg::error("Geometric::rv needs 0 <= p < 1; curr. value: " + std::to_string(p));
#ifdef PROBABILITY_LEGACY_RNG_STREAMS
    int n = 0;
    while (rng->uniformRv() < p)
        n++;
    return n;
#else
    if (p == 0.0)
        return 0;
    /* inversion: N = floor( ln U / ln p ), one uniform draw instead of N + 1 */
    const double n = std::floor( std::log(uniformOpen(rng)) / std::log(p) );
    return (n >= (double)std::numeric_limits<int>::max()) ? std::numeric_limits<int>::max() : (int)n;
#endif
}

#pragma mark - Normal

double Probability::Normal::rv(RandomVariable* rng) {

    /* Marsaglia polar method; each iteration yields two variates, the second is cached.
       The cache is only used by the RandomVariable that created it, so one generator can never
       consume another generator's output. */
    if ( availableNormalRv && normalCacheOwner == rng )
        {
        availableNormalRv = false;
        return extraNormalRv;
        }
    double v1, v2, rsq;
    do
        {
        v1 = 2.0 * rng->uniformRv() - 1.0;
        v2 = 2.0 * rng->uniformRv() - 1.0;
        rsq = v1 * v1 + v2 * v2;
        } while ( rsq >= 1.0 || rsq == 0.0 );
    const double fac = std::sqrt(-2.0 * std::log(rsq) / rsq);
    extraNormalRv = v1 * fac;
    availableNormalRv = true;
    normalCacheOwner = rng;
    return v2 * fac;
}

double Probability::Normal::rv(RandomVariable* rng, double mu, double sigma2) {
    return ( mu + std::sqrt(sigma2) * Probability::Normal::rv(rng) );
}

double Probability::Normal::pdf(double mu, double sigma2, double x) {

    return std::exp( Probability::Normal::lnPdf(mu, sigma2, x));
}

double Probability::Normal::lnPdf(double mu, double sigma2, double x) {
    //mu is mean of distribution
    //sigma2 is variance of distribution
    //x is scope of distribution
    const double d = x - mu;
    return -0.5 * std::log(2.0 * kPi * sigma2) - 0.5 * d * d / sigma2;
}

double Probability::Normal::cdf(double mu, double sigma2, double x) {

    /* erfc keeps full relative accuracy in both tails (the old rational approximation was accurate to
       ~1e-10 and returned exactly 0 or 1 beyond |z| = 12.7) */
    return stdNormalCdf( (x - mu) / std::sqrt(sigma2) );
}

double Probability::Normal::invCdf(double mu, double sigma2, double scope){

    return mu + std::sqrt(sigma2) * Probability::Normal::invCdfStandardNormal( scope );
}

namespace {
    /* Wichura, M. J. (1988) Algorithm AS 241: the percentage points of the normal distribution (PPND16). */
    constexpr double kA[8] = {
        3.3871328727963666080,     1.3314166789178437745E+2,
        1.9715909503065514427E+3,  1.3731693765509461125E+4,
        4.5921953931549871457E+4,  6.7265770927008700853E+4,
        3.3430575583588128105E+4,  2.5090809287301226727E+3 };
    constexpr double kB[8] = {
        1.0,                       4.2313330701600911252E+1,
        6.8718700749205790830E+2,  5.3941960214247511077E+3,
        2.1213794301586595867E+4,  3.9307895800092710610E+4,
        2.8729085735721942674E+4,  5.2264952788528545610E+3 };
    constexpr double kC[8] = {
        1.42343711074968357734,     4.63033784615654529590,
        5.76949722146069140550,     3.64784832476320460504,
        1.27045825245236838258,     2.41780725177450611770E-1,
        2.27238449892691845833E-2,  7.74545014278341407640E-4 };
    constexpr double kD[8] = {
        1.0,                        2.05319162663775882187,
        1.67638483018380384940,     6.89767334985100004550E-1,
        1.48103976427480074590E-1,  1.51986665636164571966E-2,
        5.47593808499534494600E-4,  1.05075007164441684324E-9 };
    constexpr double kE[8] = {
        6.65790464350110377720,     5.46378491116411436990,
        1.78482653991729133580,     2.96560571828504891230E-1,
        2.65321895265761230930E-2,  1.24266094738807843860E-3,
        2.71155556874348757815E-5,  2.01033439929228813265E-7 };
    constexpr double kF[8] = {
        1.0,                        5.99832206555887937690E-1,
        1.36929880922735805310E-1,  1.48753612908506148525E-2,
        7.86869131145613259100E-4,  1.84631831751005468180E-5,
        1.42151175831644588870E-7,  2.04426310338993978564E-15 };

    /* c[0] + c[1] r + ... + c[7] r^7 */
    inline double horner8(const double* c, double r) {
        return ((((((c[7]*r + c[6])*r + c[5])*r + c[4])*r + c[3])*r + c[2])*r + c[1])*r + c[0];
    }
}

double Probability::Normal::invCdfStandardNormal(double scope){

    if ( std::isnan(scope) )
        return scope;
    if ( scope <= 0.0 )
        return -HUGE_VAL;
    if ( 1.0 <= scope )
        return HUGE_VAL;

    const double q = scope - 0.5;
    double value;
    if ( std::fabs(q) <= 0.425 )
        {
        const double r = 0.180625 - q * q;
        value = q * horner8(kA, r) / horner8(kB, r);
        }
    else
        {
        double r = ( q < 0.0 ) ? scope : 1.0 - scope;
        r = std::sqrt( -std::log(r) );
        if ( r <= 5.0 )
            {
            r -= 1.6;
            value = horner8(kC, r) / horner8(kD, r);
            }
        else
            {
            r -= 5.0;
            value = horner8(kE, r) / horner8(kF, r);
            }
        if ( q < 0.0 )
            value = -value;
        }
    return value;
}

double Probability::Normal::quantile(double mu, double sigma2, double p) {

    /* previously used a ~1e-8 accurate approximation; AS 241 is accurate to ~1e-16 */
    return mu + std::sqrt(sigma2) * Probability::Normal::invCdfStandardNormal(p);
}

#pragma mark - Truncated Normal

double Probability::TruncatedNormal::lnPdf(double x, double mu, double sigma, double lower, double upper){
    //Per: https://people.sc.fsu.edu/~jburkardt/cpp_src/truncated_normal/truncated_normal.html
    if ( x < lower || x > upper )
        return -kInf;                                   // zero density outside the support (old code returned 0.0 = density 1)

    const double alpha = ( lower - mu ) / sigma;
    const double beta  = ( upper - mu ) / sigma;
    const double xi    = ( x - mu ) / sigma;

    /* lnNormalMass = log(Phi(beta) - Phi(alpha)) computed without catastrophic cancellation in the tails */
    return -kLnSqrt2Pi - 0.5 * xi * xi - lnNormalMass(alpha, beta) - std::log(sigma);
}

double Probability::TruncatedNormal::rv(RandomVariable* rng, double mu, double sigma, double lower, double upper){
    //Per: https://people.sc.fsu.edu/~jburkardt/cpp_src/truncated_normal/truncated_normal.html
    if ( !(sigma > 0.0) )
        Msg::error("TruncatedNormal::rv needs sigma > 0; curr. value: " + std::to_string(sigma));
    if ( !(lower <= upper) )
        Msg::error("TruncatedNormal::rv needs lower <= upper");
    if ( lower == upper )
        return lower;

    double alpha = ( lower - mu ) / sigma;
    double beta  = ( upper - mu ) / sigma;

    /* Phi() saturates at 1 in the upper tail, so inversion loses accuracy there (by alpha = 5 the interval
       mass is below 3e-7 and by alpha = 8 it is below the resolution of a double). Reflect the problem onto the
       lower tail in that case. Intervals with alpha <= 5 are inverted directly, exactly as before. */
    bool flip = false;
    if ( alpha > 5.0 )
        {
        const double t = alpha;
        alpha = -beta;
        beta  = -t;
        flip = true;
        }

    double z;
    if ( beta < -35.0 )
        {
        /* Phi underflows around -38: use exponential rejection sampling in the (reflected) tail */
        z = -stdNormalTailRv(rng, -beta, -alpha);
        }
    else
        {
        const double pa = stdNormalCdf(alpha);
        const double pb = stdNormalCdf(beta);
        const double u  = rng->uniformRv();
        z = Probability::Normal::invCdfStandardNormal( pa + u * ( pb - pa ) );
        if ( z < alpha ) z = alpha; else if ( z > beta ) z = beta;      // guard against rounding at the end points
        }
    if ( flip )
        z = -z;

    const double x = mu + sigma * z;
    return std::min( std::max( x, lower ), upper );
}

#pragma mark - Uniform

double  Probability::Uniform::pdf(double low, double high, double x) {

    return ( x < low || x > high ) ? 0.0 : 1.0 / (high - low);
}

double  Probability::Uniform::lnPdf(double low, double high, double x) {

    return ( x < low || x > high ) ? -kInf : -std::log(high - low);
}

double  Probability::Uniform::rv(RandomVariable* rng, double low, double high) {

    return low + rng->uniformRv() * (high - low);
}

double  Probability::Uniform::cdf(double low, double high, double x) {

    if (x <= low)
        return 0.0;
    else if (x >= high)
        return 1.0;
    return (x - low) / (high - low);
}

#pragma mark - Multivariate T distribution

double Probability::MultivariateT::lnPdf(const Eigen::MatrixXd* dat, const Eigen::MatrixXd* u, const Eigen::MatrixXd* scale, double dof){
    if(dof <= 0)
        Msg::error("dof needs to be greater than 0");
    if(scale->rows() != scale->cols())
        Msg::error("expected square scale matrix");
        
    //we need u and x to be p x 1
    const Eigen::Index p = scale->cols();
    const Eigen::VectorXd x  = toColumn(*dat, "MVT lnPdf: dat");
    const Eigen::VectorXd mu = toColumn(*u,   "MVT lnPdf: u");
    if(x.size() != p || mu.size() != p)
        Msg::error("MVT lnPdf: dat and u must both have length equal to the dimension of the scale matrix");

    Eigen::LLT<Eigen::MatrixXd> llt(*scale);
    if(llt.info() != Eigen::Success)
        Msg::error("MVT lnPdf: scale matrix is not positive definite");

    Eigen::VectorXd d = x - mu;
    llt.matrixL().solveInPlace(d);                       // d = L^-1 (x - mu), so d'd = (x-mu)' scale^-1 (x-mu)
    const double maha = d.squaredNorm();

    double res = Probability::Helper::lnGamma(0.5 * (dof + p));
    res -= Probability::Helper::lnGamma(0.5 * dof);
    res -= 0.5 * p * std::log(dof * kPi);
    res -= 0.5 * lnDetFromLLT(llt);
    res -= 0.5 * (dof + p) * std::log1p(maha / dof);
    
    return res;
}

#pragma mark - Multivariate Normal

std::vector<double> Probability::MultivariateNormal::rv(RandomVariable* rng, const std::vector<double>& u, const Eigen::MatrixXd* VCV){
    //u + L * z where z is n x 1 vector of standard normal draws and L L' = VCV
    const Eigen::Index n = (Eigen::Index)u.size();
    if(VCV->rows() != n)
        throw std::invalid_argument("vcv and mean have different dimensions");
    Eigen::LLT<Eigen::MatrixXd> llt = cholOrThrow(*VCV);

    Eigen::VectorXd z(n);
    for(Eigen::Index i = 0; i < n; i++)
        z(i) = Probability::Normal::rv(rng);
    lowerTriMulInPlace(llt.matrixLLT(), z);

    std::vector<double> res(n);
    for(Eigen::Index i = 0; i < n; i++)
        res[i] = u[i] + z(i);
    return res;
}

Eigen::VectorXd Probability::MultivariateNormal::rv(RandomVariable* rng, const Eigen::VectorXd& u, const Eigen::MatrixXd* VCV){

    return Probability::MultivariateNormal::rv(rng, u, *VCV);
}

Eigen::VectorXd Probability::MultivariateNormal::rv(RandomVariable* rng, const Eigen::VectorXd& u, const Eigen::MatrixXd& VCV){
    //u + L * z where z is n x 1 vector of standard normal draws and L L' = VCV
    if(VCV.rows() != u.size())
        throw std::invalid_argument("vcv and mean have different dimensions");
    Eigen::LLT<Eigen::MatrixXd> llt = cholOrThrow(VCV);

    Eigen::VectorXd z(u.size());
    for(Eigen::Index i = 0; i < z.size(); i++)
        z(i) = Probability::Normal::rv(rng);
    lowerTriMulInPlace(llt.matrixLLT(), z);
    z += u;
    return z;
}

void Probability::MultivariateNormal::rv(RandomVariable* rng, Eigen::VectorXd& out, const Eigen::VectorXd& means, const Eigen::MatrixXd& vcvCholLower){
    assert(&out != &means && "out and means must be distinct vectors");
    assert(out.size() == means.size() && out.size() == vcvCholLower.rows() && "dimension mismatch");
    for(Eigen::Index i = 0; i < out.size(); i++)
        out(i) = Probability::Normal::rv(rng);
    lowerTriMulInPlace(vcvCholLower, out);               // in place, half the flops of a dense product, no allocation
    out += means;
}

double Probability::MultivariateNormal::lnPdf(const Eigen::MatrixXd* vec, const Eigen::MatrixXd* distribVec, const Eigen::MatrixXd* VCV){
    // vec is the point, distribVec the mean, VCV the covariance; vectors may be n x 1 or 1 x n
    return mvnLnPdfCore( toColumn(*vec, "MVN lnPdf: x"), toColumn(*distribVec, "MVN lnPdf: mean"), *VCV );
}

double Probability::MultivariateNormal::lnPdf(const Eigen::VectorXd* vec, const Eigen::VectorXd* u, const Eigen::MatrixXd* VCV){
    return mvnLnPdfCore( *vec, *u, *VCV );
}

double Probability::MultivariateNormal::lnPrecisionMatrixPdf(const Eigen::VectorXd* vec, const Eigen::VectorXd* u, const Eigen::MatrixXd* VCVInv){
    // density parameterized by the precision matrix Lambda = Sigma^-1:
    //   ln f = -(n/2) ln(2 pi) + (1/2) ln|Lambda| - (1/2) (x-mu)' Lambda (x-mu)
    const Eigen::Index n = VCVInv->rows();
    if(VCVInv->cols() != n || vec->size() != n || u->size() != n)
        Msg::error("MVN lnPrecisionMatrixPdf: dimensions of x, mean and precision matrix do not agree");
    Eigen::LLT<Eigen::MatrixXd> llt(*VCVInv);
    if(llt.info() != Eigen::Success)
        Msg::error("MVN lnPrecisionMatrixPdf: precision matrix is not positive definite");

    const Eigen::VectorXd d  = *vec - *u;
    const Eigen::VectorXd Ud = llt.matrixU() * d;        // Lambda = U'U, so (x-mu)' Lambda (x-mu) = |U d|^2
    return -0.5 * n * std::log(2.0 * kPi) + 0.5 * lnDetFromLLT(llt) - 0.5 * Ud.squaredNorm();
}

std::pair<Eigen::MatrixXd, Eigen::MatrixXd> Probability::MultivariateNormal::productMVN(const Eigen::MatrixXd& mean0, const Eigen::MatrixXd& var0, const Eigen::MatrixXd& mean1, const Eigen::MatrixXd& var1){
    // N(x; m0, V0) * N(x; m1, V1)  is proportional to  N(x; m, V) with
    //   V = V0 (V0+V1)^-1 V1,    m = V1 (V0+V1)^-1 m0 + V0 (V0+V1)^-1 m1
    Eigen::LDLT<Eigen::MatrixXd> ldlt(var0 + var1);
    Eigen::MatrixXd meanProd = var1 * ldlt.solve(mean0) + var0 * ldlt.solve(mean1);
    Eigen::MatrixXd varProd  = var0 * ldlt.solve(var1);
    varProd = (0.5 * (varProd + varProd.transpose())).eval();   // exactly symmetric (rounding makes it only ~symmetric)
    
    return {meanProd, varProd};
}


#pragma mark - Wishart
  
Eigen::MatrixXd Probability::Wishart::rv(RandomVariable* rng, const Eigen::MatrixXd* V, double n){

    const int dim = (int)V->rows();
    if(V->cols() != dim)
        Msg::error("scale matrix of the Wishart must be square");
    if(n <= dim - 1)
        Msg::error("DOF must be greater than the dimension of the matrix minus one");

    Eigen::LLT<Eigen::MatrixXd> cholDec(*V);
    if(cholDec.info() != Eigen::Success)
        Msg::error("scale matrix of the Wishart is not positive definite");

    // Bartlett decomposition: W = (L A)(L A)' with A lower triangular,
    // A(i,i) = sqrt(chi^2_{n-i}), A(i,j) ~ N(0,1) for j < i.  (draw order is unchanged from the old code)
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(dim, dim);
    for(int i = 0; i < dim; i++){
        for(int j = 0; j < i; j++)
            A(i,j) = Probability::Normal::rv(rng);
        A(i,i) = std::sqrt(Probability::ChiSquare::rv(rng, n - i));
    }

    // W is positive definite by construction, so the old "retry if det <= 0" loop (an O(p^3) determinant
    // per draw) was removed.
    const Eigen::MatrixXd LA = cholDec.matrixL() * A;
    Eigen::MatrixXd W = Eigen::MatrixXd::Zero(dim, dim);
    W.selfadjointView<Eigen::Lower>().rankUpdate(LA);            // lower triangle of LA LA'
    W.triangularView<Eigen::StrictlyUpper>() = W.transpose();    // exactly symmetric
    return W;
}

double Probability::Wishart::lnPdf(const Eigen::MatrixXd* support, const Eigen::MatrixXd* scale, double dof){
    // ln f = (n-p-1)/2 ln|X| - tr(V^-1 X)/2 - np/2 ln 2 - n/2 ln|V| - ln Gamma_p(n/2)
    const int p = (int)scale->cols();
    if(scale->rows() != p || support->rows() != p || support->cols() != p)
        Msg::error("Wishart lnPdf: support and scale must be square matrices of the same size");
    if(dof <= p - 1)
        Msg::error("DOF must be greater than the dimension of the matrix minus one");

    Eigen::LLT<Eigen::MatrixXd> lltX(*support);
    Eigen::LLT<Eigen::MatrixXd> lltV(*scale);
    if (lltX.info() != Eigen::Success)
        Msg::error("X is not pos def?");
    if (lltV.info() != Eigen::Success)
        Msg::error("V is not pos def?");

    // tr(V^-1 X) = || L_V^-1 L_X ||_F^2 : one triangular solve instead of an explicit inverse
    Eigen::MatrixXd S = lltX.matrixL();
    lltV.matrixL().solveInPlace(S);

    double logP = 0.5 * (dof - p - 1.0) * lnDetFromLLT(lltX) - 0.5 * S.squaredNorm();
    logP -= 0.5 * dof * p * kLn2 + 0.5 * dof * lnDetFromLLT(lltV);
    logP -= lnMultiGamma(p, 0.5 * dof);
    return logP;
}

#pragma mark - Inverse Wishart
  
Eigen::MatrixXd Probability::InverseWishart::rv(RandomVariable* rng, const Eigen::MatrixXd* psi, double n){

    return Probability::InverseWishart::rv(rng, *psi, n);
}

void Probability::InverseWishart::rv(RandomVariable* rng, Eigen::MatrixXd& out, const Eigen::MatrixXd& psiInvCholLower, double n){

    // X = W^-1 with W = (C A)(C A)', C = chol(psi^-1) lower, A the Bartlett factor.
    // C A is lower triangular, so W^-1 = M'M with M = (C A)^-1 obtained by a triangular solve
    // (no general matrix inverse, no LU).
    const int p = (int)psiInvCholLower.rows();
    out.resize(p, p);
    Probability::InverseWishart::bartlettFactor(rng, out, n);
    const Eigen::MatrixXd CA = psiInvCholLower.triangularView<Eigen::Lower>() * out;
    Eigen::MatrixXd M = Eigen::MatrixXd::Identity(p, p);
    CA.triangularView<Eigen::Lower>().solveInPlace(M);
    out.noalias() = M.transpose() * M;
}

double Probability::InverseWishart::lnPdf(const Eigen::MatrixXd* support, const Eigen::MatrixXd* scale, double dof){

    return Probability::InverseWishart::lnPdf(*support, *scale, dof);
}

Eigen::MatrixXd Probability::InverseWishart::rv(RandomVariable* rng, const Eigen::MatrixXd& psi, double n){

    // X = L (A A')^-1 L' with L L' = psi and A the Bartlett factor ~ InverseWishart(psi, n).
    // Same random number draws, in the same order, as the old implementation, but one Cholesky
    // factorization and one triangular solve replace two explicit matrix inverses.
    const int dim = (int)psi.rows();
    if(psi.cols() != dim)
        Msg::error("scale matrix of the inverse Wishart must be square");
#ifdef PROBABILITY_LEGACY_RNG_STREAMS
    {
        // original algorithm: W ~ Wishart(psi^-1, n) via chol(psi^-1), then X = W^-1. Same distribution, but a
        // different matrix for the same random numbers, so it is kept for bit-for-bit regression tests.
        Eigen::MatrixXd psi_inv = psi.inverse();
        Eigen::LLT<Eigen::MatrixXd> lltInv(psi_inv);
        const Eigen::MatrixXd Linv = lltInv.matrixL();
        Eigen::MatrixXd Alegacy(dim, dim);
        Probability::InverseWishart::bartlettFactor(rng, Alegacy, n);
        const Eigen::MatrixXd LA = Linv * Alegacy;
        const Eigen::MatrixXd W = LA * LA.transpose();
        return W.inverse();
    }
#endif
    Eigen::LLT<Eigen::MatrixXd> llt(psi);
    if(llt.info() != Eigen::Success)
        Msg::error("scale matrix of the inverse Wishart is not positive definite");
    const Eigen::MatrixXd L = llt.matrixL();

    Eigen::MatrixXd A(dim, dim), scratch(dim, dim), out(dim, dim);
    Probability::InverseWishart::bartlettFactor(rng, A, n);
    Probability::InverseWishart::rvFromBartlett(out, scratch, L, A);
    return out;
}

double Probability::InverseWishart::lnPdf(const Eigen::MatrixXd& x, const Eigen::MatrixXd& psi, double v){

    // ln f = (v/2) ln|psi| - (vp/2) ln 2 - ln Gamma_p(v/2) - (v+p+1)/2 ln|X| - tr(psi X^-1)/2
    const int p = (int)x.cols();
    if(v <= p - 1)
        Msg::error("dof needs to be greater than p - 1");
    if(x.rows() != p || psi.rows() != p || psi.cols() != p)
        Msg::error("InverseWishart lnPdf: support and scale must be square matrices of the same size");

    Eigen::LLT<Eigen::MatrixXd> lltX(x);
    Eigen::LLT<Eigen::MatrixXd> lltPsi(psi);
    if (lltX.info() != Eigen::Success)
        Msg::error("support matrix of the inverse Wishart is not positive definite");
    if (lltPsi.info() != Eigen::Success)
        Msg::error("scale matrix of the inverse Wishart is not positive definite");

    // tr(psi X^-1) = || L_X^-1 L_psi ||_F^2
    Eigen::MatrixXd S = lltPsi.matrixL();
    lltX.matrixL().solveInPlace(S);

    const double vHalf = 0.5 * v;
    double res = vHalf * lnDetFromLLT(lltPsi) - vHalf * p * kLn2 - lnMultiGamma(p, vHalf);
    res -= 0.5 * (v + p + 1.0) * lnDetFromLLT(lltX);
    res -= 0.5 * S.squaredNorm();
    return res;
}

/* Lower-triangular Bartlett factor A: A*A^T ~ Wishart(I, dof).
   Draw order (diagonal chi-square, then the sub-diagonal normals of that
   row) is identical to the existing InverseWishart::rv(), so the random
   number stream is unchanged. This is the ONLY part of an inverse Wishart
   draw that consumes the RNG - keeping it separate is what lets the rest
   of the draw run on a worker thread. */
void Probability::InverseWishart::bartlettFactor(RandomVariable* rng, Eigen::MatrixXd& A, double n) {
 
    const int p = (int)A.rows();
    if (n <= p - 1)
        Msg::error("dof needs to be greater than p - 1");
    A.setZero();
    for (int i = 0; i < p; ++i)
        {
        A(i,i) = std::sqrt(Probability::ChiSquare::rv(rng, n - i));
        for (int j = 0; j < i; ++j)
            A(i,j) = Probability::Normal::rv(rng);
        }
}
 
/* X ~ InverseWishart(psiN, dof), given L with L*L^T = psiN and a Bartlett
   factor A drawn at `dof` degrees of freedom.
 
     W = A A^T            ~ Wishart(I, n)
     L W^-1 L^T           ~ InverseWishart(L I L^T, n) = InverseWishart(psiN, n)
     L W^-1 L^T = M M^T   with M^T = A^-1 L^T
 
   so one triangular solve and one symmetric product replace the two
   explicit matrix inverses in the current sampler. `scratch` must be
   p x p and is overwritten. Contains no RNG calls - thread safe. */
void Probability::InverseWishart::rvFromBartlett(Eigen::MatrixXd& out, Eigen::MatrixXd& scratch, const Eigen::MatrixXd& scaleCholLower, const Eigen::MatrixXd& A) {
 
    const Eigen::Index p = scaleCholLower.rows();
    scratch = scaleCholLower.transpose();
    A.triangularView<Eigen::Lower>().solveInPlace(scratch);   // scratch = A^-1 L^T
    out.resize(p, p);
    out.setZero();
    out.selfadjointView<Eigen::Lower>().rankUpdate(scratch.transpose());   // lower triangle of M M^T, half the flops of a full product
    out.triangularView<Eigen::StrictlyUpper>() = out.transpose();          // exactly symmetric
}
 
/* The dof- and psi-dependent (i.e. constant) part of the IW log density:
      (v/2)log|psi| - (v*p/2)log2 - log Gamma_p(v/2)
   Call once at construction and keep the double. */
double Probability::InverseWishart::lnNormalizingConstant(const Eigen::MatrixXd& psi, double v) {
 
    const int p = (int)psi.cols();
    if (v <= p - 1)
        Msg::error("dof needs to be greater than p - 1");
 
    Eigen::LLT<Eigen::MatrixXd> llt(psi);
    if (llt.info() != Eigen::Success)
        Msg::error("scale matrix of the inverse Wishart is not positive definite");
 
    const double vHalf = 0.5 * v;
    return vHalf * lnDetFromLLT(llt) - vHalf * p * kLn2 - lnMultiGamma(p, vHalf);
}
 
/* IW log density from a cached Cholesky factor of the support.
      log|X|            -> passed in (2*sum log L_ii, already cached)
      trace(psi X^-1)   -> || L_x^-1 L_psi ||_F^2   (one triangular solve)
   `scratch` must be p x p and is overwritten. No lgamma, no determinant,
   no inverse - thread safe. */
double Probability::InverseWishart::lnPdfFromCholesky(const Eigen::MatrixXd& xCholLower, double xLogDet, const Eigen::MatrixXd& psiCholLower, double v, double lnNormConst, Eigen::MatrixXd& scratch) {
 
    const int p = (int)xCholLower.rows();
    scratch = psiCholLower;
    xCholLower.triangularView<Eigen::Lower>().solveInPlace(scratch);
    return lnNormConst - 0.5 * (v + p + 1.0) * xLogDet - 0.5 * scratch.squaredNorm();
}


#pragma mark - LKJ

double Probability::LKJ::lnPdf(const Eigen::MatrixXd* support, double shape){

    // f(R; eta) = |R|^(eta-1) / c_p(eta)   (Lewandowski, Kurowicka & Joe 2009, eq. 16), where
    //   ln c_p = sum_{k=1}^{p-1} [ (2 eta - 2 + p - k)(p - k) ln 2 + (p - k) ln B(eta + (p-k-1)/2, eta + (p-k-1)/2) ]
    // c_p is the integral of |R|^(eta-1) over correlation matrices, so it is SUBTRACTED.
    const int dim = (int)support->rows();
    if(!(shape > 0.0))
        Msg::error("LKJ shape parameter must be > 0");

    Eigen::LLT<Eigen::MatrixXd> llt(*support);
    if(llt.info() != Eigen::Success)
        return -kInf;                                   // not positive definite: outside the support

    double lnC = 0.0;
    for(int k = 1; k <= dim - 1; k++){
        const double m = (double)(dim - k);
        const double b = shape + 0.5 * (m - 1.0);       // note: real division (the old code used integer division)
        lnC += (2.0 * shape - 2.0 + m) * m * kLn2 + m * Probability::Helper::lnBeta(b, b);
    }
    return (shape - 1.0) * lnDetFromLLT(llt) - lnC;
}

#pragma mark - Helper Functions

double Probability::Helper::beta(double a, double b) {

    return std::exp( lnBeta(a, b) );
}

double Probability::Helper::chebyshevEval(double x, const double *a, const int n) {

    double b0, b1, b2, twox;
    int i;
    
    if (n < 1 || n > 1000)
    {
        Msg::error("Cannot compute chebyshev function");
    }
    
    if (x < -1.1 || x > 1.1)
    {
        Msg::error("Cannot compute chebyshev function");
    }
    
    twox = x * 2;
    b2 = b1 = 0;
    b0 = 0;
    for (i = 1; i <= n; i++)
    {
        b2 = b1;
        b1 = b0;
        b0 = twox * b1 - b2 + a[n - i];
    }
    return (b0 - b2) * 0.5;
}

/*
 * Machine epsilon: the smallest power of 2, r, with 1 + r > 1 in double precision (2^-52).
 * The old version recomputed this with a 52-step loop on every call, and Helper::gamma() called it
 * on every evaluation.
 */
double Probability::Helper::epsilon(void) {

    return std::numeric_limits<double>::epsilon();
}

/*!
 * Gamma function for real x. The old rational approximation was coded with single-precision limits
 * (it returned infinity for x > 35.04 although Gamma(x) is finite up to x = 171.6). std::tgamma is
 * accurate to a few ulp over the whole range. Poles (x = 0, -1, -2, ...) return HUGE_VAL as before.
 */
double Probability::Helper::gamma(double x) {

    if ( x <= 0.0 && x == std::trunc(x) )
        return HUGE_VAL;
    return std::tgamma(x);
}

bool Probability::Helper::isFinite(double x) {
  
    return std::isfinite(x);
}

double Probability::Helper::lnFactorial(int n) {

    /* declared in the header but never defined in the old implementation */
    if (n < 0)
        {
        Msg::error("lnFactorial needs n >= 0; curr. value: " + std::to_string(n));
        return kNaN;
        }
    static const std::vector<double> table = []() {
        std::vector<double> t(256);
        for (int i = 0; i < 256; i++)
            t[i] = Probability::Helper::lnGamma(i + 1.0);
        return t;
    }();
    return (n < 256) ? table[n] : Probability::Helper::lnGamma(n + 1.0);
}

double Probability::Helper::lnBeta(double a, double b)
{
    if (std::isnan(a) || std::isnan(b))
        return kNaN;
    const double p = std::min(a, b);    /* := min(a,b) */
    const double q = std::max(a, b);    /* := max(a,b) */
    
    /* both arguments must be >= 0 */
    if (p < 0.0)
        return kNaN;                    /* old code printed a message and fell through */
    else if (p == 0.0)
        return kInf;                    /* B(0,q) = +Inf (the old code returned -1) */
    else if (!std::isfinite(q))
        return -kInf;                   /* B(p,+Inf) = 0 (the old code returned -1) */
    
    if (p >= 10) {
        /* p and q are big. */
        const double corr = lnGammacor(p) + lnGammacor(q) - lnGammacor(p + q);
        return std::log(q) * -0.5 + kLnSqrt2Pi + corr
            + (p - 0.5) * std::log(p / (p + q)) + q * std::log1p(-p / (p + q));
    }
    else if (q >= 10) {
        /* p is small, but q is big. */
        const double corr = lnGammacor(q) - lnGammacor(p + q);
        return lnGamma(p) + corr + p - p * std::log(p + q) + (q - 0.5) * std::log1p(-p / (p + q));
    }
    /* p and q are small: p <= q < 10. */
    return std::log(gamma(p) * (gamma(q) / gamma(p + q)));
}

/*
 * Log of the gamma function, ln|Gamma(x)|.
 * The old Pike & Hill (1966) Stirling-series routine was good to roughly 1e-10; this is the approach used by
 * R's lgammafn: |x| <= 10 via tgamma, larger x via Stirling's formula plus the Chebyshev-series correction
 * lnGammacor() (full double precision), and reflection for x < -10. Poles return +Inf.
 */
double Probability::Helper::lnGamma(double x) {

    if (std::isnan(x))
        return x;
    if (x <= 0.0 && x == std::trunc(x))
        return kInf;
    const double y = std::fabs(x);
    if (y < 1.0e-306)
        return -std::log(y);
    if (y <= 10.0)
        return std::log(std::fabs(std::tgamma(x)));
    if (y > 2.5327372760800758e+305)
        return kInf;
    if (x > 0.0)
        {
        if (x > 1.0e17)
            return x * (std::log(x) - 1.0);
        if (x > 4934720.0)
            return kLnSqrt2Pi + (x - 0.5) * std::log(x) - x;
        return kLnSqrt2Pi + (x - 0.5) * std::log(x) - x + lnGammacor(x);
        }
    /* x < -10: reflection formula */
    const double sinpiy = std::fabs(std::sin(kPi * std::fmod(y, 2.0)));
    if (sinpiy == 0.0)
        return kInf;
    return kLnSqrtPid2 + (x - 0.5) * std::log(y) - x - std::log(sinpiy) - lnGammacor(y);
}

/* Stirling-series remainder  lnGamma(x) - [ (x-0.5) ln x - x + ln sqrt(2 pi) ]  for x >= 10 (Chebyshev series). */
double Probability::Helper::lnGammacor(double x) {

    static constexpr double algmcs[15] = {
        +.1666389480451863247205729650822e+0,
        -.1384948176067563840732986059135e-4,
        +.9810825646924729426157171547487e-8,
        -.1809129475572494194263306266719e-10,
        +.6221098041892605227126015543416e-13,
        -.3399615005417721944303330599666e-15,
        +.2683181998482698748957538846666e-17,
        -.2868042435334643284144622399999e-19,
        +.3962837061046434803679306666666e-21,
        -.6831888753985766870111999999999e-23,
        +.1429227355942498147573333333333e-24,
        -.3547598158101070547199999999999e-26,
        +.1025680058010470912000000000000e-27,
        -.3401102254316748799999999999999e-29,
        +.1276642195630062933333333333333e-30
    };
    
    /* For IEEE double precision DBL_EPSILON = 2^-52 = 2.220446049250313e-16 :
     *   xbig = 2 ^ 26.5
     *   xmax = DBL_MAX / 48 =  2^1020 / 3 */
    constexpr int    nalgm = 5;
    constexpr double xbig  = 94906265.62425156;
    constexpr double xmax  = 3.745194030963158e306;
    
    if (x < 10)
    {
        Msg::error("Cannot compute log-gammacor function");
    }
    else if (x >= xmax) {
        Msg::error("Cannot compute log-gammacor function");
        /* allow to underflow below */
    }
    else if (x < xbig) {
        const double tmp = 10 / x;
        return chebyshevEval(tmp * tmp * 2 - 1, algmcs, nalgm) / x;
    }
    return 1 / (x * 12);
}

/*
 * Regularized lower incomplete beta function I_x(a,b), by the continued fraction of Lentz/Didonato-Morris
 * form. The old implementation (Soper's reduction, AS 63) stopped at a relative tolerance of 1e-7 and
 * returned the sentinel -1 if it needed more than 1000 terms.
 */
double Probability::Helper::incompleteBeta(double a, double b, double x) {
    
    if (std::isnan(a) || std::isnan(b) || std::isnan(x) || !(a > 0.0) || !(b > 0.0))
        return kNaN;
    if ( x <= 0.0 )
        return 0.0;
    if ( 1.0 <= x )
        return 1.0;

    double I, Ic;
    betaPQ(a, b, x, lnBeta(a, b), I, Ic);
    return I;
}

/*
 * Regularized lower incomplete gamma function P(alpha, x) (x is the upper limit of integration,
 * alpha the shape). The old implementation (AS 32) used a 1e-8 tolerance and returned -1 for invalid
 * arguments; this one is accurate to ~1e-15, returns 0 for x <= 0 and NaN for alpha <= 0.
 */
double Probability::Helper::incompleteGamma (double x, double alpha, double LnGamma_alpha) {

    if (std::isnan(x) || std::isnan(alpha) || !(alpha > 0.0))
        return kNaN;
    double P, Q;
    gammaPQ(alpha, x, LnGamma_alpha, P, Q);
    return P;
}

void Probability::Helper::normalize(std::vector<double>& vec) {

    double sum = 0.0;
    for (size_t i=0; i<vec.size(); i++)
        {
        if (vec[i] < 0.0)
            Msg::error("Cannot normalize a vector with negative elements");
        sum += vec[i];
        }
    if (!(sum > 0.0))
        Msg::error("Cannot normalize a vector whose elements sum to zero");
    for (size_t i=0; i<vec.size(); i++)
        vec[i] /= sum;
}

/* Standard normal quantile. The old Odeh & Evans (AS 70) approximation was good to ~1.5e-8 and returned
   the sentinel -9999 for p < 1e-20; this now uses AS 241 (~1e-16). */
double Probability::Helper::pointNormal(double prob) {

    return Probability::Normal::invCdfStandardNormal(prob);
}

double Probability::Helper::rndGamma(RandomVariable* rng, double s) {

    if (!(s > 0.0))
        {
        /* the old code printed a message and returned 0.0, which silently produced NaNs downstream */
        Msg::error("Gamma shape parameter must be greater than zero; curr. value: " + std::to_string(s));
        return kNaN;
        }
    if (s < 1.0)
        return Probability::Helper::rndGamma1(rng, s);
    if (s > 1.0)
        return Probability::Helper::rndGamma2(rng, s);
    return -std::log( uniformOpen(rng) );
}

/* Gamma(s,1) for s < 1: Ahrens & Dieter (1974) switching method (as in PAML / MrBayes). */
double Probability::Helper::rndGamma1(RandomVariable* rng, double s) {

    /* `small` was 1e-37 (a single-precision limit), which made draws below it return exactly 0:
       about 43% of Gamma(0.01) draws. 1e-300 only truncates what a double cannot represent anyway. */
    double            r, x = 0.0, small = 1e-300, w;
    thread_local static double   a, p, uf, ss = 10.0, d;
    
    if (s != ss)
        {
        a  = 1.0 - s;
        p  = a / (a + s * std::exp(-a));
        uf = p * std::pow(small / a, s);
        d  = a * std::log(a);
        ss = s;
        }
    for (;;)
        {
        r = rng->uniformRv();
        if (r > p)
            {
            x = a - std::log((1.0 - r) / (1.0 - p));
            w = a * std::log(x) - d;
            }
        else if (r > uf)
            {
            x = a * std::pow(r / p, 1.0 / s);
            w = x;
            }
        else
            return (0.0);
        r = rng->uniformRv();
        if (1.0 - r <= w && r > 0.0)
        if (r*(w + 1.0) >= 1.0 || -std::log(r) <= w)
            continue;
        break;
        }
    
    return (x);
}

/* Gamma(s,1) for s > 1: Best (1978) algorithm XG (t-distribution rejection). */
double Probability::Helper::rndGamma2(RandomVariable* rng, double s) {

    double            r, d, f, g, x;
    thread_local static double    b, h, ss = 0.0;
    
    if (s != ss)
        {
        b  = s - 1.0;
        h  = std::sqrt(3.0 * s - 0.75);
        ss = s;
        }
    for (;;)
        {
        r = rng->uniformRv();
        g = r - r * r;
        f = (r - 0.5) * h / std::sqrt(g);
        x = b + f;
        if (x <= 0.0)
            continue;
        r = rng->uniformRv();
        d = 64.0 * r * r * g * g * g;
        if (d * x < x - 2.0 * f * f || std::log(d) < 2.0 * (b * std::log(x / b) - f))
            break;
        }
    
    return (x);
}

double Probability::Helper::logAddExp(double a, double b) {
    if (a == -kInf) return b;
    if (b == -kInf) return a;
    if (a == b)     return a + kLn2;            // also covers +inf + +inf (the old code returned NaN)
    const double m = std::max(a, b);
    return m + std::log1p(std::exp(std::min(a, b) - m));
}

double Probability::Helper::lnStirlingNumber(unsigned long long n, unsigned long long k){
    // ln of the unsigned Stirling number of the first kind, ln c(n, k), memoized.
    // k > n returns -infinity (c(n,k) = 0); n == 0 or k == 0 is rejected as a usage error.
    // Stored in log space, so the table cannot overflow however large n gets, but it holds O(n^2)
    // doubles: n = 10,000 needs ~400 MB per thread.
    if(n == 0 || k == 0)
        Msg::error("lnStirling number returning -inf, as s(n,k) = 0");
        
    if (k > n) return -kInf;

    // table[i][j] = ln c(i, j) for 0 <= j <= i; rows are appended on demand
    thread_local static std::vector<std::vector<double>> table = { {0.0} };
    
    while (table.size() <= n) {
        unsigned long long i = table.size();
        const std::vector<double>& prev = table[i - 1];

        std::vector<double> row(i + 1, -kInf);                 // row[0] = ln c(i,0) = -inf
        double lnIm1 = std::log(static_cast<double>(i - 1));   // ln(0) = -inf when i = 1
        for (unsigned long long j = 1; j <= i; ++j) {
            double same = (j < i) ? prev[j] : -kInf;           // ln c(i-1, j)
            row[j] = logAddExp(lnIm1 + same, prev[j - 1]);     // c(i,j) = (i-1) c(i-1,j) + c(i-1,j-1)
        }
        table.push_back(std::move(row));                       // prev is not used after this
    }
    return table[n][k];
}


int Probability::Helper::sampleFromLogWeights(const std::vector<double>& logWeights, RandomVariable& rng){
    double maxLog = *std::max_element(logWeights.begin(), logWeights.end());
    std::vector<double> w(logWeights.size());
    double sum = 0.0;
    for(size_t j = 0; j < logWeights.size(); j++){
        w[j] = std::exp(logWeights[j] - maxLog);
        sum += w[j];
    }
    double u = rng.uniformRv() * sum, cumulative = 0.0;
    for(size_t j = 0; j < w.size(); j++){
        cumulative += w[j];
        if(u < cumulative) return (int)j;
    }
    return (int)w.size() - 1;
}
