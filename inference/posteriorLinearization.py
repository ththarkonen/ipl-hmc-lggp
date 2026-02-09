import arviz as az
import numpy as np
import pymc as pm

import pytensor.tensor as pt
import settings.parameterUtils as pau
import inference.sampleUtils as sau

from numpy.random import multivariate_normal as mvn

class ConstantMatrix( pm.gp.cov.Covariance ):
    def __init__( self, cov):
        self.cov = pt.as_tensor( cov )
        
    def full( self, X, Xs):
        # covariance matrix known, not explicitly function of X 
        return self.cov
    
    def diag( self, X):
        return pt.diag( self.cov )
    

def covarianceKernel( X, Y, lengthScale, signalSTD):

    nX = X.shape[0]
    nY = Y.shape[0]

    dims = ( nX, nY)
    K = np.zeros( dims )

    for ii in range( nX ):
        for jj in range( nY ):

            x_ii = X[ ii, :]
            x_ii = x_ii[ :, np.newaxis]

            y_jj = Y[ jj, :]
            y_jj = y_jj[ :, np.newaxis]

            d = x_ii - y_jj
            d = d.T @ d

            K[ ii, jj] = signalSTD**2 * np.exp( -0.5 * d / lengthScale**2 )

    return K


def sampleFullPrior( model, settings):

    variableNameList = [ "logShape", "logRate",
                         "mu_alpha", "mu_beta",
                         "l_shape", "l_rate",
                         "alphaSignalSTD", "betaSignalSTD",
                         "alphaNoiseSTD", "betaNoiseSTD"]
    
    varList = []

    for variableName in variableNameList:
        variable = model.named_vars[ variableName ]
        varList.append( variable )

    with model:
        priorSamples = pm.draw( varList, draws = settings["nSamples"])
        
    return priorSamples


def estimatePosteriorGP( X, mean, errorCovariance, priors, settings):

    noiseCovariance = ConstantMatrix( errorCovariance )

    with pm.Model() as model:

        posteriorMean = pm.Normal("mean", mu = priors["mean"]["mean"], sigma = priors["mean"]["sigma"])
        
        lengthScale = pm.TruncatedNormal("lengthScale", mu = priors["length"]["mean"],
                                                        sigma = priors["length"]["sigma"],
                                                        lower = priors["length"]["lower"])
        
        signalSTD = pm.HalfNormal("signalSTD", sigma = priors["signal"]["sigma"])
        noiseSTD = pm.HalfNormal("noiseSTD", sigma = priors["noise"]["sigma"])

        meanFunction = pm.gp.mean.Constant( posteriorMean )
        posteriorCovariance = signalSTD ** 2 * pm.gp.cov.ExpQuad( 1, lengthScale) + pm.gp.cov.WhiteNoise( noiseSTD )

        gp = pm.gp.Marginal( mean_func = meanFunction,
                             cov_func = posteriorCovariance)

        y_obs = gp.marginal_likelihood("y", X = X, y = mean, sigma = noiseCovariance)

        samplerSettings = {}
        samplerSettings["max_treedepth"] = settings["max_treedepth"]
        samplerSettings["target_accept"] = settings["targetAcceptanceRate"]

        gpPosteriorResult = pm.sample( draws = settings["nSamples"],
                                       cores = settings["nCores"],
                                       tune  = settings["nTuningSteps"],
                                       nuts  = samplerSettings)
        
    return gpPosteriorResult


def unravelSampleList( sampleList ):

    totalSamples = sampleList[0]

    nSampleDims = len( totalSamples.shape )

    if nSampleDims == 1:
        totalSamples = totalSamples[ :, np.newaxis]

    for samples in sampleList[1:]:

        nSampleDims = len( samples.shape )

        if nSampleDims == 1:
            samples = samples[ :, np.newaxis]

        totalSamples = np.concatenate( ( totalSamples, samples), axis = 1)

    return totalSamples


def computeCovariance( x, y):

    nSamples = y.shape[0]
    covariance = 0

    for ii in range( nSamples ):

        x_ii = x[ ii, :]
        y_ii = y[ ii, :]

        x_ii = x_ii[ :, np.newaxis]
        y_ii = y_ii[ :, np.newaxis]

        covariance += x_ii @ y_ii.T / nSamples

    return covariance


def computeCovarianceStepped( x, y, nPairs):

    nSamples = x.shape[0]
    covariance = 0

    for ii in range( nSamples ):

        x_ii = x[ ii, :]
        x_ii = x_ii[ :, np.newaxis]

        for jj in range( nPairs ):

            yIndex = ii * nPairs + jj

            y_jj = y[ yIndex, :]
            y_jj = y_jj[ :, np.newaxis]

            covariance += x_ii @ y_jj.T / nSamples / nPairs

    return covariance


def computeSLR( m, P, mu_y, P_xy, P_yy):

    # (9.13) and 

    # A: coefficients
    # b: bias
    # L: noise covariance

    A = P_xy.T @ np.linalg.inv( P )
    b = mu_y - A @ m
    L = P_yy - A @ P @ A.T

    return A, b, L


def updateMoments( y, m, P, A, b, L):

    # (10.7)

    m = m[ :, np.newaxis]
    b = b[ :, np.newaxis]

    mu = A @ m + b

    S = A @ P @ A.T + L
    K = P @ A.T @ np.linalg.inv( S )

    posteriorMean = m + K @ ( y - mu )
    posteriorCov = P - K @ S @ K.T

    return posteriorMean, posteriorCov


def computePL( data, priorSamples, initialPrior, nRepeats):

    xData = data["x"]
    yData = data["y"]

    nData = yData.shape[0]
    nSamples = priorSamples.shape[0]

    priorMean = np.mean( priorSamples, axis = 0)
    priorCovariance = np.cov( priorSamples.T )

    logShapeSamples = priorSamples[ :, 0:nData]
    logRateSamples = priorSamples[ :, nData:2*nData]

    shapeSamples = np.exp( logShapeSamples )
    rateSamples = np.exp( logRateSamples )
    
    ySamples = np.zeros( ( nData, nSamples * nRepeats))

    startIndex = 0
    stopIndex = nRepeats

    rng = np.random.default_rng()

    for ii in range( 0, nSamples):

        sampleShape = ( nData, nRepeats)
        shape_ii = shapeSamples[ ii, :][:,None]
        scale_ii = 1 / rateSamples[ ii, :][:,None]

        ySample = rng.gamma( shape_ii, scale_ii, sampleShape)
        
        ySamples[ :, startIndex:stopIndex] = ySample

        startIndex = startIndex + nRepeats
        stopIndex = stopIndex + nRepeats

    ySamples = ySamples.T
    mu_R = np.mean( ySamples, axis = 0)

    C_R = computeCovarianceStepped( priorSamples - priorMean, ySamples - mu_R, nRepeats)
    S_R = computeCovariance( ySamples - mu_R, ySamples - mu_R)

    A, b, L = computeSLR( priorMean, priorCovariance, mu_R, C_R, S_R)

    posteriorMean, posteriorCovariance = updateMoments( yData,
                                                        initialPrior["mean"],
                                                        initialPrior["covariance"],
                                                        A, b, L)
    
    posteriorMean = posteriorMean[ :, 0]

    return posteriorMean, posteriorCovariance


def samplePosterior( lggp, inputSettings = None, samplerInputSettings = None):

    data = lggp.data
    priors = lggp.priors
    model = lggp.model

    xData = data["x"]
    yData = data["y"]

    nData = yData.shape[0]
    
    settings = pau.getDefaultSettingsPL()
    samplerSettings = pau.getDefaultSamplerSettings()

    if inputSettings is not None:
        settings = pau.setParameters( settings, inputSettings)

    if samplerInputSettings is not None:
        samplerSettings = pau.setParameters( samplerSettings, samplerInputSettings)

    nSamples = settings["nSamples"]
    rng = np.random.default_rng()

    # Draw initial prior samples from the complete model
    print("Sampling the prior model...")
    priorSamples = sampleFullPrior( model, settings)
    logShapePriorSamples = priorSamples[0]
    logRatePriorSamples = priorSamples[1]
    
    logShapeRatePriorSamples = ( logShapePriorSamples, logRatePriorSamples)
    priorSamples = np.concatenate( logShapeRatePriorSamples, axis = 1)

    print("Prior model sampling done.")
    print("Starting iterative posterior linearization.")

    initialPriorMean = np.mean( priorSamples, axis = 0)
    initialPriorCovariance = np.cov( priorSamples.T )

    initialPrior = {}
    initialPrior["mean"] = initialPriorMean
    initialPrior["covariance"] = initialPriorCovariance

    #posteriorSamples = priorSamples
    posteriorMean, posteriorCov = computePL( data, priorSamples, initialPrior, settings["nRepeats"])
    
    priorMean = posteriorMean
    priorCov = posteriorCov

    inferenceSampleList = [ priorSamples ]

    for ii in range( settings["nIterations"] ):

        stable = False

        while stable is False:
            try:

                priorSamples = mvn( mean = priorMean, cov = priorCov, size = nSamples)
                
                posteriorMean, posteriorCov = computePL( data, priorSamples, initialPrior, settings["nRepeats"])
                
                priorMean = posteriorMean
                priorCov = posteriorCov

                inferenceSampleList.append( priorSamples )
                stable = True
                print("Iteration: " + str(ii))
            except Exception as e:
                stable = False

                priorCov = priorCov + 0.001 * np.diag( np.ones( priorCov.shape[0] ) )

                print("Resample: " + str(ii))
                print( e )
                break

    posteriorSamples = mvn( mean = posteriorMean, cov = posteriorCov, size = nSamples)            
    inferenceSampleList.append( posteriorSamples )

    logShapeMean = posteriorMean[ 0:nData ]
    logRateMean = posteriorMean[ nData:2*nData ]

    logShapeCov = posteriorCov[ 0:nData, 0:nData]
    logRateCov = posteriorCov[ nData:2*nData, nData:2*nData]

    logShapeGP = estimatePosteriorGP( X = xData,
                                      mean = logShapeMean,
                                      errorCovariance = logShapeCov,
                                      priors = priors["shape"],
                                      settings = samplerSettings)
    
    logRateGP = estimatePosteriorGP( X = xData,
                                     mean = logRateMean,
                                     errorCovariance = logRateCov,
                                     priors = priors["rate"],
                                     settings = samplerSettings)
    
    logShapePosteriorSamples = posteriorSamples[ :, 0:nData]
    logRatePosteriorSamples = posteriorSamples[ :, nData:2*nData]

    shapePosteriorSamples = np.exp( logShapePosteriorSamples )
    ratePosteriorSamples = np.exp( logRatePosteriorSamples )
    yPosteriorSamples = rng.gamma( shapePosteriorSamples, 1 / ratePosteriorSamples)

    posteriorSamples = {}
    posteriorSamples["y"] = yPosteriorSamples
    posteriorSamples["shape"] = shapePosteriorSamples
    posteriorSamples["rate"] = ratePosteriorSamples

    variableNames = ["mean", "lengthScale", "signalSTD", "noiseSTD"]

    for variableName in variableNames:

        if variableName == "mean":
            key = "mu_alpha"
        elif variableName == "lengthScale":
            key = "l_shape"
        elif variableName == "signalSTD":
            key = "alphaSignalSTD"
        elif variableName == "noiseSTD":
            key = "alphaNoiseSTD"
        else:
            continue
        
        variableSamples = sau.getSamples( variableName, logShapeGP)
        posteriorSamples[ key ] = variableSamples

    for variableName in variableNames:

        if variableName == "mean":
            key = "mu_beta"
        elif variableName == "lengthScale":
            key = "l_rate"
        elif variableName == "signalSTD":
            key = "betaSignalSTD"
        elif variableName == "noiseSTD":
            key = "betaNoiseSTD"
        else:
            continue
        
        variableSamples = sau.getSamples( variableName, logRateGP)
        posteriorSamples[ key ] = variableSamples

    return inferenceSampleList, posteriorSamples


def samplePosteriorPredictive( xStar, lggp):

    rng = np.random.default_rng()
    xData = lggp.data["x"]

    nData = xData.shape[0]
    nPredictions = xStar.shape[0]
    nSamples = lggp.results["pl"]["posterior"]["samples"]["y"].shape[0]

    shapeMean = lggp.results["pl"]["posterior"]["mean"]["mu_alpha"]
    rateMean = lggp.results["pl"]["posterior"]["mean"]["mu_beta"]

    shapeLengthScale = lggp.results["pl"]["posterior"]["mean"]["l_shape"]
    rateLengthScale = lggp.results["pl"]["posterior"]["mean"]["l_rate"]

    shapeSignalSTD = lggp.results["pl"]["posterior"]["mean"]["alphaSignalSTD"]
    rateSignalSTD = lggp.results["pl"]["posterior"]["mean"]["betaSignalSTD"]

    shapeNoiseSTD = lggp.results["pl"]["posterior"]["mean"]["alphaNoiseSTD"]
    rateNoiseSTD = lggp.results["pl"]["posterior"]["mean"]["betaNoiseSTD"]

    shapeGP = [ shapeMean, shapeLengthScale, shapeSignalSTD, shapeNoiseSTD]
    rateGP = [ rateMean, rateLengthScale, rateSignalSTD, rateNoiseSTD]

    gps = [ shapeGP, rateGP]

    dims = ( nSamples, nPredictions)
    logShapePredictiveSamples = np.zeros( dims )
    logRatePredictiveSamples = np.zeros( dims )

    for ii, gp in enumerate( gps ): 

        mean = gp[0]
        lengthScale = gp[1]
        signalSTD = gp[2]
        noiseSTD = gp[3]

        K_xx = covarianceKernel( xData, xData, lengthScale, signalSTD) + noiseSTD**2 * np.eye( nData )
        K_xxS = covarianceKernel( xData, xStar, lengthScale, signalSTD)
        K_xSxS = covarianceKernel( xStar, xStar, lengthScale, signalSTD)

        invK_xx = np.linalg.inv( K_xx )

        predictiveMeanPrefix = K_xxS.T @ invK_xx
        predictiveCovariance = K_xSxS - K_xxS.T @ invK_xx @ K_xxS

        for jj in range( nSamples ):

            if ii == 0:
                sample_jj = lggp.results["pl"]["posterior"]["samples"]["shape"][ jj, :]
            else:
                sample_jj = lggp.results["pl"]["posterior"]["samples"]["rate"][ jj, :]

            sample_jj = np.log( sample_jj ) - mean

            predictiveMean_jj = mean + predictiveMeanPrefix @ sample_jj
            predictiveSample_jj = mvn( mean = predictiveMean_jj, cov = predictiveCovariance, size = 1)

            if ii == 0:
                logShapePredictiveSamples[ jj, :] = predictiveSample_jj
            else:
                logRatePredictiveSamples[ jj, :] = predictiveSample_jj

            print(jj)

    shapePredictiveSamples = np.exp( logShapePredictiveSamples )
    ratePredictiveSamples = np.exp( logRatePredictiveSamples )
    yPredictiveSamples = rng.gamma( shapePredictiveSamples, 1 / ratePredictiveSamples)

    predictiveSamples = {}
    predictiveSamples["y"] = yPredictiveSamples
    predictiveSamples["shape"] = shapePredictiveSamples
    predictiveSamples["rate"] = ratePredictiveSamples

    return {}, predictiveSamples


if __name__ == "__main__":
    pass