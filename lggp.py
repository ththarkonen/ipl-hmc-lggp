import time
import numpy as np
import pymc as pm

import settings.priorUtils as pru
import inference.sampleUtils as sau
import inference.hamiltonianMonteCarlo as hmcSampler
import inference.posteriorLinearization as plSampler
import inference.posteriorLinearizationExactPosterior as plexSampler

class logGaussianGammaProcess():
    def __init__( self, data, priors = None):

        modelPriors = pru.getDefaultPriors()
        modelPriors = pru.setPriors( modelPriors, priors)

        self.data = data
        self.priors = modelPriors
        self.model = self.__setupModel()
        self.temperingModel = self.__setupModel()

        self.results = {}
        self.results["hmc"] = {}
        self.results["pl"] = {}
        self.results["plex"] = {}
        

    def __setupModel( self ):

        xData = self.data["x"]
        yData = self.data["y"]   

        sp = self.priors["shape"]
        rp = self.priors["rate"] 

        print( xData.shape )

        xStar = np.linspace( 0, 1, 1)
        xStar = xStar[ :, None]
        xStar[0] = xData[0]

        with pm.Model() as model:

            predictionLocations = pm.Data("xStar", xStar)

            logShapeMean = pm.Normal("mu_alpha", mu = sp["mean"]["mean"], sigma = sp["mean"]["sigma"])
            logRateMean = pm.Normal("mu_beta", mu = rp["mean"]["mean"], sigma = rp["mean"]["sigma"])

            logShapeLengthScale = pm.TruncatedNormal("l_shape", mu = sp["length"]["mean"],
                                                                sigma = sp["length"]["sigma"],
                                                                lower = sp["length"]["lower"])
            
            logRateLengthScale = pm.TruncatedNormal("l_rate", mu = rp["length"]["mean"],
                                                            sigma = rp["length"]["sigma"],
                                                            lower = rp["length"]["lower"])

            logShapeSignalSTD = pm.HalfNormal("alphaSignalSTD", sigma = sp["signal"]["sigma"])
            logRateSignalSTD = pm.HalfNormal("betaSignalSTD", sigma = rp["signal"]["sigma"])

            logShapeNoiseSTD = pm.HalfNormal("alphaNoiseSTD", sigma = sp["noise"]["sigma"])
            logRateNoiseSTD = pm.HalfNormal("betaNoiseSTD", sigma = rp["noise"]["sigma"])

            logShapeMeanFunction = pm.gp.mean.Constant( logShapeMean )
            logRateMeanFunction = pm.gp.mean.Constant( logRateMean )

            logShapeCovariance = logShapeSignalSTD ** 2 * pm.gp.cov.ExpQuad( 1, logShapeLengthScale) + pm.gp.cov.WhiteNoise( logShapeNoiseSTD )
            logRateCovariance = logRateSignalSTD ** 2 * pm.gp.cov.ExpQuad( 1, logRateLengthScale) + pm.gp.cov.WhiteNoise( logRateNoiseSTD )

            logShapeGP = pm.gp.Latent( mean_func = logShapeMeanFunction, cov_func = logShapeCovariance)
            logRateGP = pm.gp.Latent( mean_func = logRateMeanFunction, cov_func = logRateCovariance)

            logShape = logShapeGP.prior("logShape", X = xData)
            logRate = logRateGP.prior("logRate", X = xData)

            tempShape = np.exp( logShape )
            tempRate = np.exp( logRate )

            shape = pm.Deterministic("shape", tempShape)
            rate = pm.Deterministic("rate", tempRate)

            obs = pm.Gamma("y", alpha = shape[ :, None], beta = rate[ :, None], observed = yData)

            logShapePredictive = logShapeGP.conditional("logShapePredictive", Xnew = predictionLocations)
            logRatePredictive = logRateGP.conditional("logRatePredictive", Xnew = predictionLocations)

        return model
    

    def hmc( self, settings = None):

        start = time.time()
        result, posteriorSamples = hmcSampler.samplePosterior( self, inputSettings = settings)
        end = time.time()

        self.results["hmc"]["inference"] = result
        self.results["hmc"]["settings"] = settings
        self.results["hmc"]["wallTime"] = end - start

        self.results["hmc"]["posterior"] = {}
        self.results["hmc"]["posterior"]["mean"] = {}
        self.results["hmc"]["posterior"]["median"] = {}
        self.results["hmc"]["posterior"]["lowerBound"] = {}
        self.results["hmc"]["posterior"]["upperBound"] = {}
        self.results["hmc"]["posterior"]["samples"] = posteriorSamples

        for variableName in posteriorSamples:

            estimates = sau.computeStandardEstimates( posteriorSamples[ variableName] )

            self.results["hmc"]["posterior"]["mean"][ variableName ] = estimates[0]
            self.results["hmc"]["posterior"]["median"][ variableName ] = estimates[1]
            self.results["hmc"]["posterior"]["lowerBound"][ variableName ] = estimates[2]
            self.results["hmc"]["posterior"]["upperBound"][ variableName ] = estimates[3]


    def pl( self, settings = None, samplerSettings = None):

        start = time.time()
        result, posteriorSamples = plSampler.samplePosterior( lggp = self,
                                                      inputSettings = settings,
                                                      samplerInputSettings = samplerSettings)
        
        end = time.time()
        self.results["pl"]["inference"] = result
        self.results["pl"]["settings"] = settings
        self.results["pl"]["wallTime"] = end - start

        self.results["pl"]["posterior"] = {}
        self.results["pl"]["posterior"]["mean"] = {}
        self.results["pl"]["posterior"]["median"] = {}
        self.results["pl"]["posterior"]["lowerBound"] = {}
        self.results["pl"]["posterior"]["upperBound"] = {}
        self.results["pl"]["posterior"]["samples"] = posteriorSamples

        for variableName in posteriorSamples:

            estimates = sau.computeStandardEstimates( posteriorSamples[ variableName] )

            self.results["pl"]["posterior"]["mean"][ variableName ] = estimates[0]
            self.results["pl"]["posterior"]["median"][ variableName ] = estimates[1]
            self.results["pl"]["posterior"]["lowerBound"][ variableName ] = estimates[2]
            self.results["pl"]["posterior"]["upperBound"][ variableName ] = estimates[3]


    def plex( self, settings = None, samplerSettings = None):

        start = time.time()
        result, posteriorSamples = plexSampler.samplePosterior( lggp = self,
                                                      inputSettings = settings,
                                                      samplerInputSettings = samplerSettings)
    
        end = time.time()
        self.results["plex"]["inference"] = result
        self.results["plex"]["settings"] = settings
        self.results["plex"]["wallTime"] = end - start

        self.results["plex"]["posterior"] = {}
        self.results["plex"]["posterior"]["mean"] = {}
        self.results["plex"]["posterior"]["median"] = {}
        self.results["plex"]["posterior"]["lowerBound"] = {}
        self.results["plex"]["posterior"]["upperBound"] = {}
        self.results["plex"]["posterior"]["samples"] = posteriorSamples

        for variableName in posteriorSamples:

            estimates = sau.computeStandardEstimates( posteriorSamples[ variableName] )

            self.results["plex"]["posterior"]["mean"][ variableName ] = estimates[0]
            self.results["plex"]["posterior"]["median"][ variableName ] = estimates[1]
            self.results["plex"]["posterior"]["lowerBound"][ variableName ] = estimates[2]
            self.results["plex"]["posterior"]["upperBound"][ variableName ] = estimates[3]

    
    def samplePosteriorPredictive( self, xStar, mode = "hmc"):

        if mode == "hmc":
            __, predictiveSamples = hmcSampler.samplePosteriorPredictive( xStar, self)
        elif mode == "pl":
            __, predictiveSamples = plSampler.samplePosteriorPredictive( xStar, self)
        else:
            msg = "Unknown mode or posterior distribution sampling"
            msg += " has not been performed with the method: " + mode
            raise ValueError( msg )

        self.results[ mode ]["predictive"] = {}
        self.results[ mode ]["predictive"]["mean"] = {}
        self.results[ mode ]["predictive"]["median"] = {}
        self.results[ mode ]["predictive"]["lowerBound"] = {}
        self.results[ mode ]["predictive"]["upperBound"] = {}
        self.results[ mode ]["predictive"]["samples"] = predictiveSamples

        for variableName in predictiveSamples:

            estimates = sau.computeStandardEstimates( predictiveSamples[ variableName ] )

            self.results[ mode ]["predictive"]["mean"][ variableName ] = estimates[0]
            self.results[ mode ]["predictive"]["median"][ variableName ] = estimates[1]
            self.results[ mode ]["predictive"]["lowerBound"][ variableName ] = estimates[2]
            self.results[ mode ]["predictive"]["upperBound"][ variableName ] = estimates[3]

    
if __name__ == "__main__":
    pass