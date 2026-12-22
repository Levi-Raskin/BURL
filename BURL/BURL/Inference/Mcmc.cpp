#include "Mcmc.hpp"
#include "Msg.hpp"
#include "Model.hpp"
#include "RandomVariable.hpp"
#include "Tree.hpp"
#include "UserSettings.hpp"
#include "WriteTSV.hpp"

#include <iomanip>
#include <iostream>


Mcmc::Mcmc(int ng, int pf, int sf, Model* m) : model(m), numCycles(ng), printFrequency(pf), sampleFrequency(sf) {
    UserSettings& settings = UserSettings::userSettings();
    tracerFileName = settings.getOutputFile() + "_Outfile.tsv";
}

void Mcmc::run(void) {
    double lnProposalRatio = model->update();
    if(lnProposalRatio != std::numeric_limits<double>::max())
        Msg::error("some parameter is not Gibbs!");
    for (int n = 1; n <= numCycles; n++) {
        model->update();
        if (n % printFrequency == 0)
            {
            double curLnL = model->lnLikelihood();
            std::cout << std::fixed << std::setprecision(2);
            std::cout << n << " -- " << curLnL;
            model->print();
            }
            
        model->updateForAcceptance();
        
        if (n == 1 || n == numCycles || n % sampleFrequency == 0 )
            sample(n, model->lnLikelihood());
    }
}

void Mcmc::sample(int n, double lnL) {
    if(n == 1){
        w.addFilepath(tracerFileName, true);
        std::vector<std::string> cn = {"n", "lnL"};
        std::vector<std::string> headStr = model->getParameterNames();
        cn.insert( cn.end(), headStr.begin(), headStr.end() );
        w.addColumnNamesTSV(cn);
    }

    std::vector<double> dat = {(double)n, lnL};
    std::vector<double> parmStr = model->getParameterString();
    dat.insert( dat.end(), parmStr.begin(), parmStr.end() );
    w.appendDataTSV(dat);

    if (n == numCycles){
        w.closeTSV();
    }
}
