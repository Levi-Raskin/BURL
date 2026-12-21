#include "Parameter.hpp"



Parameter::Parameter(double prob, Model* m, std::string n) : parmName(n), model(m), proposalProbability(prob), adaptiveProposalActive(false), parmPrintsToConsole(true) {

}

Parameter::Parameter(double prob, std::string n) : parmName(n), model(nullptr), proposalProbability(prob), adaptiveProposalActive(false), parmPrintsToConsole(true) {

}
