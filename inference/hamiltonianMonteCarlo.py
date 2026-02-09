import pymc as pm
import numpy as np
import settings.parameterUtils as pau
import inference.sampleUtils as sau


def samplePosterior( lggp, inputSettings = None):

    model = lggp.model
    settings = pau.getDefaultSamplerSettings()

    if inputSettings is not None:
        settings = pau.setParameters( settings, inputSettings)

    inference = __sampler( model, settings)
        
    shapePosteriorSamples = sau.getSamples( variableName = "shape", inferenceObject = inference)
    ratePosteriorSamples = sau.getSamples( variableName = "rate", inferenceObject = inference)
    yPosteriorSamples = np.random.default_rng().gamma( shapePosteriorSamples, 1 / ratePosteriorSamples)
    
    variableNames = ["mu_alpha", "mu_beta", "l_shape", "l_rate",
                     "alphaSignalSTD", "betaSignalSTD",
                     "alphaNoiseSTD", "betaNoiseSTD"]
    
    posteriorSamples = {}
    posteriorSamples["y"] = yPosteriorSamples
    posteriorSamples["shape"] = shapePosteriorSamples
    posteriorSamples["rate"] = ratePosteriorSamples

    for variableName in variableNames:
        
        variableSamples = sau.getSamples( variableName, inference)
        posteriorSamples[ variableName] = variableSamples
    
    return inference, posteriorSamples


def samplePosteriorPredictive( xStar, lggp):

    fields = ["logShapePredictive", "logRatePredictive"]

    lggp.model.set_data("xStar", xStar)
    predictive = pm.sample_posterior_predictive( lggp.results["hmc"]["inference"],
                                                 lggp.model,
                                                 var_names = fields,
                                                 predictions = True,
                                                 extend_inferencedata = True)
    
    print( predictive )

    logShapePredictiveSamples = sau.getSamples( variableName = "logShapePredictive", inferenceObject = predictive, group = "predictions")
    logRatePredictiveSamples = sau.getSamples( variableName = "logRatePredictive", inferenceObject = predictive, group = "predictions")
    
    shapePredictiveSamples = np.exp( logShapePredictiveSamples)
    ratePredictiveSamples = np.exp( logRatePredictiveSamples)
    
    yPredictiveSamples = np.random.default_rng().gamma( shapePredictiveSamples, 1 / ratePredictiveSamples)

    predictiveSamples = {}
    predictiveSamples["y"] = yPredictiveSamples
    predictiveSamples["shape"] = shapePredictiveSamples
    predictiveSamples["rate"] = ratePredictiveSamples

    return predictive, predictiveSamples


def __sampler( lggpModel, settings):      

    samplerSettings = {}
    samplerSettings["max_treedepth"] = settings["max_treedepth"]
    samplerSettings["early_max_treedepth"] = settings["early_max_treedepth"]
    samplerSettings["target_accept"] = settings["targetAcceptanceRate"]

    variableNames = [ "logShape", "logRate",
                      "shape", "rate",
                      "mu_alpha", "mu_beta",
                      "l_shape", "l_rate",
                      "alphaSignalSTD", "betaSignalSTD",
                      "alphaNoiseSTD", "betaNoiseSTD"]

    hmcInferenceObject = pm.sample( model = lggpModel,
                                    init = "jitter+adapt_diag",
                                    var_names = variableNames,
                                    draws = settings["nSamples"],
                                    cores = settings["nCores"],
                                    tune  = settings["nTuningSteps"],
                                    nuts  = samplerSettings)
        
    return hmcInferenceObject


if __name__ == "__main__":
    pass