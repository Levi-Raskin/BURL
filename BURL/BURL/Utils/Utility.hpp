#ifndef Utility_hpp
#define Utility_hpp

#include <string>
#include <utility>
#include <vector>

//eigen matrixxd forward declaration
namespace Eigen {
    template<typename _Scalar, int _Rows, int _Cols, int _Options, int _MaxRows, int _MaxCols>
    class Matrix;
    using MatrixXd = Matrix<double, -1, -1, 0, -1, -1>;
    using VectorXd = Matrix<double, -1, 1, 0, -1, 1>;    // Dynamic size double column vector
}

namespace  Utility {
    namespace Math{
        // ln( sum_{i >= first} exp(x_i) ), computed stably; -infinity if the range is empty or every term is -infinity
        double                      logSumExp(const std::vector<double>& x, size_t first = 0);
        // standard error of ln(mean_i exp(x_i)) over i >= first, from batch means; NaN if there are too few samples
        double                      logMeanExpStdErr(const std::vector<double>& x, size_t first = 0, int numBatches = 20);
    }
    namespace Strings{
        bool                        isMissingToken(const std::string& s);
        bool                        parseDouble(const std::string& s, double& x);
        std::vector<std::string>    splitLine(const std::string& line, char delim);
        std::string                 trim(const std::string& s);
    }
    namespace Table{
        struct Raw{
            std::vector<std::string>                colnames;   // the whole header row, including the row-name column's header
            std::vector<std::string>                rownames;
            std::vector<std::vector<std::string>>   cells;      // data cells, without the row-name column
            std::vector<int>                        lines;      // line number in the file of each data row
        };
        Raw                                         read(const std::string& path, char delim, bool rn, bool cn);
        std::vector<std::vector<double>>            toNumbers(const Raw& t, const std::string& path, bool rn);
    }
    namespace Bayesian{
        std::pair<double, double>   credibleInterval(Eigen::VectorXd v);
        std::pair<double, double>   credibleIntervalBurnIn(const Eigen::Ref<const Eigen::VectorXd>& v, double bi);
        std::pair<double, double>   hpdIntervalBurnIn(Eigen::VectorXd v, double bi);
        bool                        multimodalCredibleInterval(double x, Eigen::VectorXd v, double bi);
    }
    namespace Shapes{
        Eigen::MatrixXd generateUnitCirclePoints(int n);
        Eigen::MatrixXd generateUnitSpherePoints(int n);
    }
    namespace EigenUtils {
        void            deleteColumn(Eigen::MatrixXd& matrix, unsigned int colToDelete);
        void            deleteRow(Eigen::MatrixXd& matrix, unsigned int rowToDelete);
        Eigen::MatrixXd kroneckerProduct(Eigen::MatrixXd& matrix0, Eigen::MatrixXd& matrix1);
        void            printEigen(Eigen::MatrixXd e);
        void            printEigenR(Eigen::MatrixXd e);
        Eigen::MatrixXd vectorMatrix2Eigen(std::vector<std::vector<double>> v);
    }
}

#endif
