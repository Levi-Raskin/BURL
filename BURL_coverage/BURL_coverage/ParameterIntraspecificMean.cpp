#include "ParameterIntraspecificMean.hpp"
#include "ParameterIntraspecificVarianceGibbs.hpp"
#include "PhylogeneticModel.hpp"
#include "Probability.hpp"
#include "RandomVariable.hpp"

#include <cmath>
#include <iostream>

ParameterIntraspecificMean::ParameterIntraspecificMean(double prob, std::string n, Eigen::MatrixXd* data, PhylogeneticModel* p) : Parameter(prob, n),
    model(p),
    tipData(data),
    varianceCovariance(nullptr),
    cachedVcvVersion(0),
    numAcceptances(0),
    numRejections(0),
    windowSize(0.5),
    proposalScale(0.0),
    targetAcceptanceRate(0.43),
    upperAcceptanceRate(0.44),
    lowerAcceptanceRate(0.42),
    proposalDirty(true),
    recentAccepts(0),
    recentWindow(1000),
    ngAdaptive(50000),
    nObs((int)data->rows()),
    nTraits((int)data->cols()){

    mean.push_back(tipData->colwise().mean());
    mean.push_back(mean[0]);
    adaptiveProposalActive = true;

    proposalCholLower.resize(nTraits, nTraits);

}

double ParameterIntraspecificMean::lnProbability(void){
    //not needed; accounted for by multivariateBrownian Motion
    return 0.0;
}

void ParameterIntraspecificMean::print(void){
    std::cout << " " << std::endl;
}

double ParameterIntraspecificMean::update(void){
    return updateMHmvNDraw();
}

double ParameterIntraspecificMean::updateMHmvNDraw(void){
    RandomVariable& rng = RandomVariable::randomVariableInstance();

    if(adaptiveProposalActive == true){
        const unsigned long totalSamples = numAcceptances + numRejections;
        if(totalSamples >= (unsigned long)ngAdaptive){
            adaptiveProposalActive = false;
        }else if(totalSamples % 50 == 0 && recentAcceptRej.empty() == false){
            const double acceptanceRate = (double)recentAccepts / (double)recentAcceptRej.size();
            if(acceptanceRate < lowerAcceptanceRate){
                windowSize /= 1.05;
                proposalDirty = true;
            }else if(acceptanceRate > upperAcceptanceRate){
                windowSize *= 1.05;
                proposalDirty = true;
            }
        }
    }

    const unsigned long v = varianceCovariance->getVersion();
    if(proposalDirty == true || v != cachedVcvVersion){
        proposalScale     = windowSize / std::sqrt((double)nObs);
        proposalCholLower = proposalScale * varianceCovariance->getCholeskyLower();
        cachedVcvVersion  = v;
        proposalDirty     = false;
    }

    Probability::MultivariateNormal::rv(&rng, mean[0], mean[1], proposalCholLower);
    return 0.0;
}

void ParameterIntraspecificMean::syncNumObservations(void){
    nObs = (int)tipData->rows();
    if(nObs < 1)
        nObs = 1;
    proposalDirty = true;
}

void ParameterIntraspecificMean::recordOutcome(bool accepted){
    if((int)recentAcceptRej.size() == recentWindow){
        if(recentAcceptRej.front() == true)
            recentAccepts--;
        recentAcceptRej.pop_front();
    }
    recentAcceptRej.push_back(accepted);
    if(accepted == true)
        recentAccepts++;
}

void ParameterIntraspecificMean::updateForAcceptance(void){
    mean[1] = mean[0];
    numAcceptances++;
    recordOutcome(true);
}

void ParameterIntraspecificMean::updateForRejection(void){
    mean[0] = mean[1];
    numRejections++;
    recordOutcome(false);
}
