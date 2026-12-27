#include "Msg.hpp"
#include "ParameterDouble.hpp"
#include "RandomVariable.hpp"
#include "ParameterIntraspecificMean.hpp"
#include "ParameterIntraspecificVarianceGibbs.hpp"
#include "BURL.hpp"
#include "Probability.hpp"
#include "TipModelV2.hpp"
#include "UserSettings.hpp"

#include <cmath>
#include <iostream>
#include <limits>


TipModelV2::TipModelV2(std::string tn, Eigen::MatrixXd d, BURL* m) : TipModelInterface(),
    tipDataIncomplete(d),
    model(m),
    taxonMean(nullptr),
    taxonVariance(nullptr),
    tipName(tn),
    dataVersion(0),
    lnLCacheVcvVersion(0),
    lnLCacheDataVersion(0),
    patternCacheVcvVersion(0),
    traceTerm(0.0),
    sigmaLogDet(0.0),
    cachedLnL(0.0), cachedLnP(0.0),
    acceptedLnL(0.0), acceptedLnP(0.0),
    lnLDirty(true), lnPDirty(true),
    lnLCacheValid(false), patternCacheValid(false),
    reportsVariance(true),
    hasMissingData(false),
    numCols((int)d.cols()),
    numRows((int)d.rows()),
    numImputationRejections(0), numImputationAcceptances(0){
    
    //Data wrangling and setting up tipDataComplete and missingPkVals objects
    for(int i = 0; i < tipDataIncomplete.rows(); i++){
        for(int j = 0; j < tipDataIncomplete.cols(); j++){
            if(std::isnan(tipDataIncomplete(i,j))){
                ParameterDouble* newParm = new ParameterDouble(
                    0.0,
                    "missing_" + tipName + "_(" + std::to_string(i) + "," + UserSettings::userSettings().getTraitLabel(j) + ")"
                );
                newParm->setParmPrintConsole(false);
                parameters.push_back(newParm);
                missingPkVals.emplace(std::make_pair(i, j), newParm);
            }
        }
    }
    updatedImpPkDoubles.reserve(parameters.size()); // avoiding memory shuffling overhead later
    updatedImpPkIdx.reserve(parameters.size());

    std::map<std::vector<int>, int> patternIdByKey;

    for(int i = 0; i < numRows; i++){
        if(tipDataIncomplete.row(i).array().isNaN().any()){
            std::vector<int> missIdx, obsIdx;
            missIdx.reserve(numCols);
            obsIdx.reserve(numCols);
            for(int j = 0; j < numCols; j++){
                if(std::isnan(tipDataIncomplete(i,j)))
                    missIdx.push_back(j);
                else
                    obsIdx.push_back(j);
            }

            auto it = patternIdByKey.find(missIdx);
            int patternIdx;
            if(it == patternIdByKey.end()){
                patternIdx = (int)patternMissingIdx.size();
                patternIdByKey.emplace(missIdx, patternIdx);
                patternMissingIdx.push_back(missIdx);
                patternObsIdx.push_back(obsIdx);
                patternRows.push_back({});
            }else{
                patternIdx = it->second;
            }
            patternRows[patternIdx].push_back(i);
        }
    }

    if(numRows == 1)
        Msg::warning("One observation given for " + tn + " | treating as species mean known without uncertainty");
    if(numRows == 1 && missingPkVals.empty() == false)
        Msg::error("Imputation of species mean missing data not yet supported; coming soon");

    if(numRows > 1 && missingPkVals.empty() == false){
        for(int j = 0; j < numCols; j++){
            double sum = 0.0;
            int    nObserved = 0;
            for(int i = 0; i < numRows; i++){
                if(std::isnan(tipDataIncomplete(i,j)) == false){
                    sum += tipDataIncomplete(i,j);
                    nObserved++;
                }
            }
            if(nObserved == 0)
                Msg::error("Taxon " + tipName + " has no observed values for trait " + UserSettings::userSettings().getTraitLabel(j));
            const double colMean = sum / (double)nObserved;
            for(int i = 0; i < numRows; i++){
                auto it = missingPkVals.find(std::make_pair(i, j));
                if(it != missingPkVals.end() && it->second != nullptr){
                    it->second->setValue(colMean);
                    it->second->updateForAcceptance(); //sync the parameter's saved copy
                }
            }
        }
    }

    updateTipDataComplete();

    if(numRows > 1){
        taxonVariance = new ParameterIntraspecificVarianceGibbs(1.0, tipName + "_vcv", &tipDataComplete, this, m->getOmegaHyper());
        taxonVariance->setParmPrintConsole(false);
        taxonMean = new ParameterIntraspecificMean(10.0, tipName + "_mean", &tipDataComplete);
        parameters.push_back(taxonMean);
        parameters.push_back(taxonVariance);
        taxonVariance->setMean(taxonMean);

        taxonVariance->update();
        taxonVariance->updateForAcceptance();

        hasMissingData = tipDataIncomplete.array().isNaN().any();

        //preallocs
        xDiff.resize(numCols);
        scratchVec.resize(numCols);
        scratchMat.resize(numCols, numCols);

        // Observed entries never change, so cache them per missingness
        // pattern once instead of gathering them on every imputation move.
        patternObsData.resize(patternRows.size());
        patternGain.resize(patternRows.size());
        patternCondChol.resize(patternRows.size());
        for(size_t g = 0; g < patternRows.size(); g++){
            const std::vector<int>& oIdx = patternObsIdx[g];
            patternObsData[g].resize((int)patternRows[g].size(), (int)oIdx.size());
            for(size_t k = 0; k < patternRows[g].size(); k++)
                for(size_t c = 0; c < oIdx.size(); c++)
                    patternObsData[g]((int)k, (int)c) = tipDataIncomplete(patternRows[g][k], oIdx[c]);
        }

        log2pi   = std::log(2 * PI);
        numCnumR = (double)numCols * (double)numRows;
        term1    = -numCnumR / 2 * log2pi;

        cachedLnL = computeLnLikelihood();
        cachedLnP = computeLnPriorProbability();
        lnLDirty  = false;
        lnPDirty  = false;
        acceptedLnL = cachedLnL;
        acceptedLnP = cachedLnP;
    }else{
        mu = tipDataIncomplete.row(0);
    }
}

TipModelV2::~TipModelV2(void){
    if(numRows > 1){
        for(auto& s : missingPkVals)
            delete s.second;
        delete taxonMean;
        delete taxonVariance;
    }
}

const Eigen::VectorXd& TipModelV2::getTipMean(void){
    if(numRows == 1)
        return mu;
    return taxonMean->getValue();
}

std::vector<std::string> TipModelV2::getParameterNames(void){
    parmNames.clear();
    for(int p = 0; p < parameters.size(); p++){
        ParameterIntraspecificMean* pim = dynamic_cast<ParameterIntraspecificMean*>(parameters[p]);
        ParameterIntraspecificVarianceGibbs* piv = dynamic_cast<ParameterIntraspecificVarianceGibbs*>(parameters[p]);
        if(pim != nullptr){
            for(int i = 0; i < numCols; i++)
                parmNames.push_back(pim->getName()+ "_" + UserSettings::userSettings().getTraitLabel(i));
        }else if(piv != nullptr){
            if(reportsVariance == false)
                continue;
            for(int i = 0; i < numCols; i++)
                for(int j = 0; j < numCols; j++)
                    parmNames.push_back(piv->getName() + "_(" + UserSettings::userSettings().getTraitLabel(i) + "," + UserSettings::userSettings().getTraitLabel(j) + ")");
        }else{
            parmNames.push_back(parameters[p]->getName());
        }
    }
    if(numRows > 1 && reportsVariance == true)     // a single-observation tip has no intraspecific VCV, hence no omega
        parmNames.push_back(tipName + "_omega");
    return parmNames;
}

std::vector<double> TipModelV2::getParameterString(void){
    parmValues.clear();
    for(int i = 0; i < parameters.size(); i++){
        ParameterDouble* pt = dynamic_cast<ParameterDouble*>(parameters[i]);
        ParameterIntraspecificMean* pim = dynamic_cast<ParameterIntraspecificMean*>(parameters[i]);
        ParameterIntraspecificVarianceGibbs* piv = dynamic_cast<ParameterIntraspecificVarianceGibbs*>(parameters[i]);
        if(pt != nullptr){
            parmValues.push_back(pt->getValue());
        }else if(pim != nullptr){
            scratchVec = pim->getValue();
            for(int k = 0; k < scratchVec.size(); k++)
                parmValues.push_back(scratchVec(k));
        }else if(piv != nullptr){
            if(reportsVariance == false)
                continue;
            scratchMat = piv->getValue();
            for(int r = 0; r < scratchMat.rows(); r++)
                for(int c = 0; c < scratchMat.cols(); c++)
                    parmValues.push_back(scratchMat(r,c));
        }else{
            parmValues.push_back(-1.0);
        }
    }
    if(numRows > 1 && reportsVariance == true)
        parmValues.push_back(taxonVariance->getOmega());
    return parmValues;
}

void TipModelV2::print(void){
    if(numRows > 1){
        for(Parameter* p : parameters)
            if(p->getParmPrintConsole() == true)
                std::cout << p->getName() << " a/r: " << p->getAcceptanceRatio() << " " << p->getAdaptiveProposalActive();
    }
}

// BURLSharedVCV draws one VCV for all tips. Each tip keeps its own parameter object, which holds the tip's data
// moments and caches, and that object is made to carry the shared value.
void TipModelV2::adoptVariance(ParameterIntraspecificVarianceGibbs& shared){
    if(numRows == 1)
        return;
    taxonVariance->copyStateFrom(shared);
    lnLDirty = true;    // evaluated lazily, as after completeVarianceDraw
    lnPDirty = true;
}

#pragma mark - Probability calculations

// ------- log likelihood ------- //
double TipModelV2::lnLikelihood(void){
    if(lnLDirty){
        cachedLnL = computeLnLikelihood();
        lnLDirty  = false;
    }
    return cachedLnL;
}

double TipModelV2::computeLnLikelihood(void){
    if(numRows == 1)
        return 0.0;

    if(lnLCacheValid == false ||
       lnLCacheVcvVersion  != taxonVariance->getVersion() ||
       lnLCacheDataVersion != dataVersion)
        refreshLikelihoodCaches();

    xDiff = taxonVariance->getDataMean() - taxonMean->getValue();
    taxonVariance->getCholeskyLower().triangularView<Eigen::Lower>().solveInPlace(xDiff);

    return term1 - 0.5 * (double)numRows * sigmaLogDet
                 - 0.5 * (traceTerm + (double)numRows * xDiff.squaredNorm());
}

void TipModelV2::refreshLikelihoodCaches(void){
    const Eigen::MatrixXd& L = taxonVariance->getCholeskyLower();
    scratchMat = taxonVariance->getCenteredScatter();
    L.triangularView<Eigen::Lower>().solveInPlace(scratchMat);              // L^-1 Sc
    L.transpose().triangularView<Eigen::Upper>().solveInPlace(scratchMat);  // Sigma^-1 Sc
    traceTerm           = scratchMat.trace();
    sigmaLogDet         = taxonVariance->getLogDeterminant();
    lnLCacheVcvVersion  = taxonVariance->getVersion();
    lnLCacheDataVersion = dataVersion;
    lnLCacheValid       = true;
}

// ------- log prior ------- //

double TipModelV2::lnPriorProbability(void){
    if(lnPDirty){
        cachedLnP = computeLnPriorProbability();
        lnPDirty  = false;
    }
    return cachedLnP;
}

double TipModelV2::computeLnPriorProbability(void){
    if(numRows == 1)
        return 0.0;
    return taxonVariance->lnProbability();
}

#pragma mark - Proposal mechanisms

// Imputes the missing values of this tip (Gibbs); the means and VCV are drawn in BURL's sweep.
double TipModelV2::update(void){
    if(numRows == 1)
        return 0.0;
    if(hasMissingData == false)
        Msg::error("nothing to impute within " + tipName + "; it should not be in BURL's tip-move list");

    updatePkGibbs();
    lnLDirty = true;
    lnPDirty = false;   // the IW prior on Sigma is untouched by imputation
    return std::numeric_limits<double>::max();
}

void TipModelV2::updateForAcceptance(void){
    if(numRows > 1){
        //tipDataComplete is already updated; no need to rebuild it
        numImputationAcceptances++;
        for(ParameterDouble* p : updatedImpPkDoubles)
            p->updateForAcceptance();
        acceptedLnL = lnLikelihood();
        acceptedLnP = lnPriorProbability();
    }
}

void TipModelV2::updateForRejection(void){
    if(numRows > 1){
        numImputationRejections++;
        for(size_t k = 0; k < updatedImpPkDoubles.size(); k++){
            updatedImpPkDoubles[k]->updateForRejection();
            tipDataComplete(updatedImpPkIdx[k].first, updatedImpPkIdx[k].second) = updatedImpPkDoubles[k]->getValue();
        }
        dataVersion++;
        taxonVariance->markDataDirty();
        cachedLnL = acceptedLnL;
        cachedLnP = acceptedLnP;
        lnLDirty  = false;
        lnPDirty  = false;
    }
}

// ------- Mean ------- //

void TipModelV2::setMean(const Eigen::VectorXd& m){
    if(numRows == 1)
        Msg::error("tried to set the mean of " + tipName + ", whose species mean is fixed without error");
    if((int)m.size() != numCols)
        Msg::error("mean of the wrong dimension handed to " + tipName);
    taxonMean->setValue(m);
    lnLDirty = true;
    lnPDirty = false;
}

void TipModelV2::commitMeanDraw(void){
    if(numRows == 1)
        return;
    taxonMean->updateForAcceptance();   // mean[1] = mean[0]
    acceptedLnL = lnLikelihood();       // already computed by BURL's lnLikelihood()
    acceptedLnP = lnPriorProbability();
}

void TipModelV2::revertMeanDraw(void){
    if(numRows == 1)
        return;
    taxonMean->updateForRejection();    // mean[0] = mean[1]
    cachedLnL = acceptedLnL;
    cachedLnP = acceptedLnP;
    lnLDirty  = false;
    lnPDirty  = false;
}

const Eigen::VectorXd& TipModelV2::getDataMean(void){
    if(numRows == 1)
        Msg::error("no intraspecific data moments for " + tipName);
    return taxonVariance->getDataMean();
}

// ------- VCV ------- //

const Eigen::MatrixXd& TipModelV2::getVarianceCholeskyLower(void){
    if(numRows == 1)
        Msg::error("no intraspecific VCV for " + tipName);
    return taxonVariance->getCholeskyLower();
}

const Eigen::MatrixXd& TipModelV2::getVarianceInverse(void){
    if(numRows == 1)
        Msg::error("no intraspecific VCV for " + tipName);
    return taxonVariance->getInverse();
}

void TipModelV2::drawVarianceBartlett(RandomVariable* rng){
    if(numRows == 1)
        return;
    taxonVariance->drawBartlettFactor(rng);
}

void TipModelV2::completeVarianceDraw(void){
    if(numRows == 1)
        return;
    taxonVariance->completeGibbsDraw();
    lnLDirty = true;    // likelihood and prior are evaluated lazily, once the rest of the sweep has finished
    lnPDirty = true;
}

void TipModelV2::drawOmega(void){
    if(numRows == 1)
        return;
    taxonVariance->updateOmega(taxonVariance->getCholeskyLower());
    lnPDirty = true;
}

void TipModelV2::commitVarianceDraw(void){
    if(numRows == 1)
        return;
    taxonVariance->updateForAcceptance();
    acceptedLnL = lnLikelihood();
    acceptedLnP = lnPriorProbability();
}

void TipModelV2::revertVarianceDraw(void){
    if(numRows == 1)
        return;
    taxonVariance->updateForRejection();
    cachedLnL = acceptedLnL;
    cachedLnP = acceptedLnP;
    lnLDirty  = false;
    lnPDirty  = false;
}


// ------- Missing data ------- //

void TipModelV2::getObservedInformation(Eigen::MatrixXd& A, Eigen::VectorXd& b, double& c){
    if(numRows == 1)
        Msg::error("no intraspecific data moments for " + tipName);
    const Eigen::MatrixXd& S = taxonVariance->getValue();
    A = Eigen::MatrixXd::Zero(numCols, numCols);
    b = Eigen::VectorXd::Zero(numCols);
    c = 0.0;
    std::map<std::vector<int>, Eigen::LLT<Eigen::MatrixXd>> cholByPattern;
    for(int i = 0; i < numRows; i++){
        std::vector<int> o;
        for(int j = 0; j < numCols; j++)
            if(std::isnan(tipDataIncomplete(i, j)) == false)
                o.push_back(j);
        const int no = (int)o.size();
        auto it = cholByPattern.find(o);
        if(it == cholByPattern.end()){
            Eigen::MatrixXd sOO(no, no);
            for(int r = 0; r < no; r++)
                for(int q = 0; q < no; q++)
                    sOO(r, q) = S(o[r], o[q]);
            it = cholByPattern.emplace(o, Eigen::LLT<Eigen::MatrixXd>(sOO)).first;
            if(it->second.info() != Eigen::Success)
                Msg::error("Cholesky decomposition failed for " + tipName);
        }
        Eigen::VectorXd y(no);
        for(int r = 0; r < no; r++)
            y(r) = tipDataIncomplete(i, o[r]);
        const Eigen::VectorXd s = it->second.solve(y);
        const Eigen::MatrixXd inv = it->second.solve(Eigen::MatrixXd::Identity(no, no));
        for(int r = 0; r < no; r++){
            b(o[r]) += s(r);
            for(int q = 0; q < no; q++)
                A(o[r], o[q]) += inv(r, q);
        }
        c += -0.5 * y.dot(s) - 0.5 * ((double)no * log2pi + 2.0 * it->second.matrixLLT().diagonal().array().log().sum());
    }
}

void TipModelV2::updateTipDataComplete(void){
    tipDataComplete = tipDataIncomplete; //populated tip data (replaces NAN with associated parameter double value
    for(int i = 0; i < tipDataComplete.rows(); i++)
        for(int j = 0; j < tipDataComplete.cols(); j++)
            if(std::isnan(tipDataIncomplete(i,j))){
                auto key = std::make_pair(i, j);
                auto it = missingPkVals.find(key);
                if (it == missingPkVals.end() || it->second == nullptr)
                    Msg::error("missingPkVals missing key");
                tipDataComplete(i, j) = it->second->getValue();
            }
}

void TipModelV2::refreshPatternCaches(void){
    const Eigen::MatrixXd& S = taxonVariance->getValue();

    for(size_t g = 0; g < patternMissingIdx.size(); g++){
        const std::vector<int>& mIdx = patternMissingIdx[g];
        const std::vector<int>& oIdx = patternObsIdx[g];
        const int nm = (int)mIdx.size();
        const int no = (int)oIdx.size();

        sigma11.resize(nm, nm);
        sigma12.resize(nm, no);
        sigma22.resize(no, no);

        for(int i = 0; i < nm; i++){
            for(int j = 0; j < nm; j++)
                sigma11(i, j) = S(mIdx[i], mIdx[j]);
            for(int j = 0; j < no; j++)
                sigma12(i, j) = S(mIdx[i], oIdx[j]);
        }
        for(int i = 0; i < no; i++)
            for(int j = 0; j < no; j++)
                sigma22(i, j) = S(oIdx[i], oIdx[j]);

        Eigen::LLT<Eigen::MatrixXd> llt22(sigma22);
        if(llt22.info() != Eigen::Success)
            Msg::error("Cholesky decomposition failed for " + tipName);

        patternGain[g] = llt22.solve(sigma12.transpose()).transpose(); // Sigma12 Sigma22^-1
        sigmaCond      = sigma11;
        sigmaCond.noalias() -= patternGain[g] * sigma12.transpose();

        Eigen::LLT<Eigen::MatrixXd> lltCond(sigmaCond);
        if(lltCond.info() != Eigen::Success)
            Msg::error("conditional VCV is not positive definite for " + tipName);
        patternCondChol[g] = lltCond.matrixL();
    }
    patternCacheVcvVersion = taxonVariance->getVersion();
    patternCacheValid      = true;
}

void TipModelV2::updatePkGibbs(void){
    RandomVariable& rng = RandomVariable::randomVariableInstance();

    if(patternRows.empty())
        Msg::error("updatePkGibbs called for " + tipName + " but no missingness patterns are present");

    if(patternCacheValid == false || patternCacheVcvVersion != taxonVariance->getVersion())
        refreshPatternCaches();

    const Eigen::VectorXd& tipMean = taxonMean->getValue();

    updatedImpPkDoubles.clear();
    updatedImpPkIdx.clear();

    // Pick a missingness-pattern group at random.
    int groupIdx = (int)(rng.uniformRv() * patternRows.size());
    if(groupIdx >= (int)patternRows.size())
        groupIdx = (int)patternRows.size() - 1;   // guard against uniformRv() == 1.0

    const std::vector<int>& missingIdx  = patternMissingIdx[groupIdx];
    const std::vector<int>& obsIdx      = patternObsIdx[groupIdx];
    const std::vector<int>& rowsInGroup = patternRows[groupIdx];

    const int numMissing = (int)missingIdx.size();
    const int numObs     = (int)obsIdx.size();

    if(obsIdx.empty())
        Msg::error("all tip data is missing for a row in " + tipName);

    u1.resize(numMissing);
    u2.resize(numObs);
    uCond.resize(numMissing);
    newVals.resize(numMissing);
    x2MinusU2.resize(numObs);

    for(int i = 0; i < numMissing; i++)
        u1(i) = tipMean(missingIdx[i]);
    for(int i = 0; i < numObs; i++)
        u2(i) = tipMean(obsIdx[i]);

    for(size_t k = 0; k < rowsInGroup.size(); k++){
        const int rowToUpdate = rowsInGroup[k];

        x2MinusU2 = patternObsData[groupIdx].row((int)k).transpose() - u2;
        uCond     = u1;
        uCond.noalias() += patternGain[groupIdx] * x2MinusU2;

        // draws into the preallocated newVals with the cached factor - no
        // Cholesky, no allocation
        Probability::MultivariateNormal::rv(&rng, newVals, uCond, patternCondChol[groupIdx]);

        for(int idx = 0; idx < numMissing; idx++){
            const int j = missingIdx[idx];
            auto key = std::make_pair(rowToUpdate, j);
            auto it = missingPkVals.find(key);
            if (it != missingPkVals.end() && it->second != nullptr) {
                it->second->setValue(newVals(idx));
                updatedImpPkDoubles.push_back(it->second);
                updatedImpPkIdx.push_back(key);
            } else {
                Msg::error("Error: missing imputedPkVals entry");
            }
            tipDataComplete(rowToUpdate, j) = newVals(idx);
        }
    }

    dataVersion++;
    taxonVariance->markDataDirty();
}
