#include "ParameterIntraspecificMean.hpp"
#include "Msg.hpp"

#include <iostream>

ParameterIntraspecificMean::ParameterIntraspecificMean(double prob, std::string n, Eigen::MatrixXd* data) : Parameter(prob, n){

    mean.push_back(data->colwise().mean());
    mean.push_back(mean[0]);
    setParmPrintConsole(false);
}

double ParameterIntraspecificMean::lnProbability(void){
    //not needed; accounted for by multivariateBrownian Motion
    return 0.0;
}

void ParameterIntraspecificMean::print(void){
    std::cout << " " << std::endl;
}

double ParameterIntraspecificMean::update(void){
    Msg::error("the mean of a tip is drawn in BURL's sweep (setValue), not by update()");
    return 0.0;
}

void ParameterIntraspecificMean::updateForAcceptance(void){
    mean[1] = mean[0];
}

void ParameterIntraspecificMean::updateForRejection(void){
    mean[0] = mean[1];
}
