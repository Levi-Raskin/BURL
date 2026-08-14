#include "Msg.hpp"
#include "ParameterDouble.hpp"
#include "RandomVariable.hpp"
#include "ParameterIntraspecificMean.hpp"
#include "ParameterIntraspecificVarianceGibbs.hpp"
#include "BURL.hpp"
#include "Probability.hpp"
#include "TipModelV2.hpp"

#include <cmath>
#include <iostream>
#include <limits>

TipModelV2::TipModelV2(std::string tn, Eigen::MatrixXd d, BURL* m) : PhylogeneticModel(),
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
    hasMissingData(false), gibbsPkUpdate(false), meanMoved(false),
    numCols((int)d.cols()),
    numRows((int)d.rows()),
    numImputationRejections(0), numImputationAcceptances(0){

    //Data wrangling and setting up tipDataComplete and missingPkVals objects
    for(int i = 0; i < tipDataIncomplete.rows(); i++){
        for(int j = 0; j < tipDataIncomplete.cols(); j++){
            if(std::isnan(tipDataIncomplete(i,j))){
                ParameterDouble* newParm = new ParameterDouble(
                    0.0,
                    "missing_" + tipName + "_(" + std::to_string(i) + "," + std::to_string(j) + ")"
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

    // Seed the imputed cells at the observed column mean rather than at the
    // ParameterDouble default. Costs nothing and starts the imputation Gibbs
    // sampler somewhere sensible instead of dragging the initial species mean
    // toward the default value during burn-in.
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
                Msg::error("Taxon " + tipName + " has no observed values for trait " + std::to_string(j));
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
        taxonVariance = new ParameterIntraspecificVarianceGibbs(1.0, tipName + "_vcv", &tipDataComplete, this);
        taxonVariance->setParmPrintConsole(false);
        taxonMean = new ParameterIntraspecificMean(10.0, tipName + "_mean", &tipDataComplete, m);
        taxonVariance->setParmPrintConsole(false);
        parameters.push_back(taxonMean);
        parameters.push_back(taxonVariance);
        taxonMean->setVarianceCovarianceMatrix(taxonVariance);
        taxonVariance->setMean(taxonMean);

        taxonVariance->update();
        taxonVariance->updateForAcceptance();

        hasMissingData = tipDataIncomplete.array().isNaN().any();

        rebuildUpdatableParameters();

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

        // prime the caches so that the very first accept/reject has a valid
        // "last accepted" value to fall back on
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
                parmNames.push_back(pim->getName()+ "_" + std::to_string(i));
        }else if(piv != nullptr){
            for(int i = 0; i < numCols; i++)
                for(int j = 0; j < numCols; j++)
                    parmNames.push_back(piv->getName() + "_(" + std::to_string(i) + "," +  std::to_string(j) + ")");
        }else{
            parmNames.push_back(parameters[p]->getName());
        }
    }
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
            scratchMat = piv->getValue();
            for(int r = 0; r < scratchMat.rows(); r++)
                for(int c = 0; c < scratchMat.cols(); c++)
                    parmValues.push_back(scratchMat(r,c));
        }else{
            parmValues.push_back(-1.0);
        }
    }
    return parmValues;
}

/* sum_i (y_i - mu)' S^-1 (y_i - mu)
     = trace(S^-1 Sc) + n (ybar - mu)' S^-1 (ybar - mu)
   with Sc the centred scatter. The first term depends only on Sigma and the
   data, so it is cached and refreshed once per VCV draw; a mean proposal then
   costs one p-vector triangular solve instead of an O(n p^2) pass with a
   fresh Cholesky. For Homo sapiens (n in the hundreds) that is the single
   biggest per-cycle saving in the model. */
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

double TipModelV2::computeLnPriorProbability(void){
    if(numRows == 1)
        return 0.0;
    return taxonVariance->lnProbability();
}

double TipModelV2::lnLikelihood(void){
    if(lnLDirty){
        cachedLnL = computeLnLikelihood();
        lnLDirty  = false;
    }
    return cachedLnL;
}

double TipModelV2::lnPriorProbability(void){
    if(lnPDirty){
        cachedLnP = computeLnPriorProbability();
        lnPDirty  = false;
    }
    return cachedLnP;
}

void TipModelV2::print(void){
    if(numRows > 1){
//        std::cout << " -- ";
        for(Parameter* p : parameters)
            if(p->getParmPrintConsole() == true)
                std::cout << p->getName() << " a/r: " << p->getAcceptanceRatio() << " " << p->getAdaptiveProposalActive();
//        std::cout << "\n";
    }
}

void TipModelV2::rebuildUpdatableParameters(void){
    double sum = 0.0;
    for (Parameter* p : parameters)
        sum += p->getProposalProbability();
    if(sum > 0.0)
        for (Parameter* p : parameters)
            p->setProposalProbability(p->getProposalProbability()/sum);

    updatableParameters.clear();
    for (Parameter* p : parameters)
        if (p->getProposalProbability() > 0.0)
            updatableParameters.push_back(p);
}

/* Called by BURL when the intraspecific VCVs are being redrawn as one joint
   Gibbs block, so the per-tip VCV move must be taken out of the mixture. */
void TipModelV2::disableVarianceMove(void){
    if(numRows == 1)
        return;
    taxonVariance->setProposalProbability(0.0);
    rebuildUpdatableParameters();
}

/* Likewise for the mean: once BURL sweeps it with an exact Gibbs draw the
   random-walk proposal is strictly worse, so take it out of the mixture. The
   console line goes with it - a Gibbs move accepts every time and an
   acceptance ratio pinned at 1.0 is noise on the screen, not diagnostics. */
void TipModelV2::disableMeanMove(void){
    if(numRows == 1)
        return;
    taxonMean->setProposalProbability(0.0);
    taxonMean->setParmPrintConsole(false);
    rebuildUpdatableParameters();
}

// ---------------------------------------------------------------------
//  joint mean sweep
// ---------------------------------------------------------------------

/* mu moved, so the (ybar - mu) term of the likelihood is stale. Note what is
   NOT invalidated: traceTerm and log|Sigma| are functions of Sigma and the
   data only, so the cached factorization survives; the centred scatter and
   data mean are functions of the data only, so the VCV parameter needs no
   markDataDirty(); and the pattern caches for imputation depend on Sigma
   alone. This is the whole payoff of splitting the quadratic form the way
   computeLnLikelihood() does - a new mean costs one p-vector solve. */
void TipModelV2::setMean(const Eigen::VectorXd& m){
    if(numRows == 1)
        Msg::error("tried to set the mean of " + tipName + ", whose species mean is fixed without error");
    if((int)m.size() != numCols)
        Msg::error("mean of the wrong dimension handed to " + tipName);
    taxonMean->setValue(m);
    lnLDirty = true;
    lnPDirty = false;   // the IW prior on Sigma is untouched by the mean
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
    return taxonVariance->getDataMean();        // refreshes if imputation moved the data
}

const Eigen::MatrixXd& TipModelV2::getVarianceCholeskyLower(void){
    if(numRows == 1)
        Msg::error("no intraspecific VCV for " + tipName);
    return taxonVariance->getCholeskyLower();
}

double TipModelV2::update(void){
    if(numRows == 1)
        return 0.0;
    RandomVariable& rng = RandomVariable::randomVariableInstance();
    meanMoved = false;

    // With BURL sweeping both the mean and the VCV as joint Gibbs blocks the
    // within-tip mixture is usually empty, and imputation is the only thing
    // left to do. Falling through to the mixture below would index an empty
    // updatableParameters.
    const bool onlyImputation = updatableParameters.empty();
    if(onlyImputation == true && hasMissingData == false)
        Msg::error("nothing left to update within " + tipName + "; it should not be in BURL's tip-move list");

    if(hasMissingData == true && (onlyImputation == true || rng.uniformRv() < 0.1)){
        gibbsPkUpdate = true;
        updatePkGibbs();
        lnLDirty = true;
        lnPDirty = false;   // the IW prior on Sigma is untouched by imputation
        return std::numeric_limits<double>::max();
    }else{
        gibbsPkUpdate = false;
        Parameter* parm = nullptr;
        double sum = 0.0;
        double u = rng.uniformRv();
        for (Parameter* p : updatableParameters)
            {
            sum += p->getProposalProbability();
            if (u < sum)
                {
                parm = p;
                break;
                }
            }
        if (parm == nullptr)
            parm = updatableParameters.back();
        updatedParameter = parm;
        double hr = updatedParameter->update();
        meanMoved = (parm == static_cast<Parameter*>(taxonMean));
        lnLDirty  = true;
        lnPDirty  = (meanMoved == false); // prior depends on Sigma only
        return hr;
    }
}

void TipModelV2::updateForAcceptance(void){
    if(numRows > 1){
        if(gibbsPkUpdate == true){
            //tipDataComplete is already updated; no need to rebuild it
            numImputationAcceptances++;
            for(ParameterDouble* p : updatedImpPkDoubles)
                p->updateForAcceptance();
        }else{
            updatedParameter->updateForAcceptance();
        }
        acceptedLnL = lnLikelihood();
        acceptedLnP = lnPriorProbability();
    }
}

void TipModelV2::updateForRejection(void){
    if(numRows > 1){
        if(gibbsPkUpdate == true){
            numImputationRejections++;
            // restore only the cells that were touched instead of rebuilding
            // the whole completed matrix through the missingPkVals map
            for(size_t k = 0; k < updatedImpPkDoubles.size(); k++){
                updatedImpPkDoubles[k]->updateForRejection();
                tipDataComplete(updatedImpPkIdx[k].first, updatedImpPkIdx[k].second) = updatedImpPkDoubles[k]->getValue();
            }
            dataVersion++;
            taxonVariance->markDataDirty();
        }else{
            updatedParameter->updateForRejection();
        }
        // the state is back to the last accepted one, so the last accepted
        // likelihood and prior are valid again - no recomputation needed
        cachedLnL = acceptedLnL;
        cachedLnP = acceptedLnP;
        lnLDirty  = false;
        lnPDirty  = false;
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

/* Sigma12 Sigma22^-1 and chol(Sigma11 - Sigma12 Sigma22^-1 Sigma21) depend
   only on Sigma, not on the mean or the data, so they are built once per VCV
   draw rather than once per imputation move - and, critically, once per
   pattern rather than once per row. The old code factorized sigmaCond inside
   Probability::MultivariateNormal::rv() for every single row. */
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

// ---------------------------------------------------------------------
//  joint / parallel VCV sweep
// ---------------------------------------------------------------------

void TipModelV2::drawVarianceBartlett(RandomVariable* rng){
    if(numRows == 1)
        return;
    taxonVariance->drawBartlettFactor(rng);
}

/* Runs on a worker thread. Touches only this tip model, its own two
   parameters and its own scratch buffers; reads (never writes) the mean. */
void TipModelV2::completeVarianceDraw(void){
    if(numRows == 1)
        return;
    taxonVariance->completeGibbsDraw();
    cachedLnL = computeLnLikelihood();
    cachedLnP = computeLnPriorProbability();
    lnLDirty  = false;
    lnPDirty  = false;
}

void TipModelV2::commitVarianceDraw(void){
    if(numRows == 1)
        return;
    taxonVariance->updateForAcceptance();
    acceptedLnL = cachedLnL;
    acceptedLnP = cachedLnP;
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
