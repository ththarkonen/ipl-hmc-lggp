import time
import arviz as az
import numpy as np
import pymc as pm

import pytensor.tensor as pt
import settings.parameterUtils as pau
import inference.sampleUtils as sau
from pymc.step_methods.hmc.nuts import NUTS
from pymc import BlockedStep
from pymc.util import get_value_vars_from_user_vars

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


def getVariablesByName( model, names):

    variables = []

    for name in names:
        variable = model.named_vars[ name ]
        variables.append( variable )

    return variables

def constructPosteriorGP( X, mean, errorCovariance, priors, names):

    noiseCovariance = ConstantMatrix( errorCovariance )

    with pm.Model() as model:

        posteriorMean = names[0]
        lengthScale = names[1]
        signalSTD = names[2]
        noiseSTD = names[3]

        meanFunction = pm.gp.mean.Constant( posteriorMean )
        posteriorCovariance = signalSTD ** 2 * pm.gp.cov.ExpQuad( 1, lengthScale) + pm.gp.cov.WhiteNoise( noiseSTD )

        gp = pm.gp.Marginal( mean_func = meanFunction,
                             cov_func = posteriorCovariance)

        y_obs = gp.marginal_likelihood("y", X = X, y = mean, sigma = noiseCovariance)
        
    return model, posteriorCovariance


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


def __sampler( lggp, pl, settings, samplerSettings):

    data = lggp.data
    xData = data["x"]
    
    shapeThetaNames = ["mu_alpha", "l_shape", "alphaSignalSTD", "alphaNoiseSTD"]
    rateThetaNames = ["mu_beta", "l_rate", "betaSignalSTD", "betaNoiseSTD"]
    
    shapeVars = getVariablesByName( lggp.model, shapeThetaNames)
    rateVars  = getVariablesByName( lggp.model, rateThetaNames)

    kappas = np.linspace( 0, 1, samplerSettings["nTemperingSteps"])

    inferences = []
    hmcInferenceObject = None

    nutsSettings = {}
    nutsSettings["max_treedepth"] = samplerSettings["max_treedepth"]
    nutsSettings["early_max_treedepth"] = samplerSettings["early_max_treedepth"]
    nutsSettings["target_accept"] = samplerSettings["targetAcceptanceRate"]

    with lggp.temperingModel as m:

        shapeVars = getVariablesByName( m, shapeThetaNames)
        rateVars  = getVariablesByName( m, rateThetaNames)

        shapeVars = get_value_vars_from_user_vars(model = m, vars = shapeVars)
        rateVars = get_value_vars_from_user_vars(model = m, vars = rateVars)

        kappaRV = pm.Data( name = "kappa", value = kappas[0])

        mu_alpha = shapeVars[0]
        l_shape = shapeVars[1]
        alphaSignalSTD = shapeVars[2]
        alphaNoiseSTD = shapeVars[3]

        mu_beta = rateVars[0]
        l_rate = rateVars[1]
        betaSignalSTD = rateVars[2]
        betaNoiseSTD = rateVars[3]

        K_shape = alphaSignalSTD**2 * pm.gp.cov.ExpQuad(1, l_shape)(xData) + pt.eye( xData.shape[0]) * alphaNoiseSTD**2
        K_shape = K_shape + pt.as_tensor( pl["logShape"]["covariance"] )
        meanLogShape = mu_alpha * pt.ones(xData.shape[0])
        eShape = pl["logShape"]["mean"] - meanLogShape

        K_rate = betaSignalSTD**2 * pm.gp.cov.ExpQuad(1, l_rate)(xData) + pt.eye( xData.shape[0]) * betaNoiseSTD**2
        K_rate = K_rate + pt.as_tensor( pl["logRate"]["covariance"] )
        meanLogRate = mu_beta * pt.ones(xData.shape[0])
        eRate = pl["logRate"]["mean"] - meanLogRate

        L_shape = pt.slinalg.cholesky(K_shape)
        L_rate = pt.slinalg.cholesky(K_rate)

        logdetK_shape = 2 * pt.sum(pt.log(pt.diag(L_shape)))
        logdetK_rate = 2 * pt.sum(pt.log(pt.diag(L_rate)))

        gp_logp_shape = -0.5 * ( pt.dot( eShape, pt.slinalg.solve( K_shape, eShape) ) + logdetK_shape + xData.shape[0] * pt.log( 2*np.pi ) )
        gp_logp_rate  = -0.5 * ( pt.dot( eRate, pt.slinalg.solve( K_rate, eRate) ) + logdetK_rate + xData.shape[0] * pt.log( 2*np.pi ) )


        pm.Potential( name = "Tempered posterior logp",
                    var = - ( 1 - kappaRV ) * m.logp()
                          + ( 1 - kappaRV ) * gp_logp_shape 
                          + ( 1 - kappaRV ) * gp_logp_rate )

        for ii, kappa in enumerate( kappas[:-1] ):

            if ii < 2: adapt = "jitter+adapt_diag"
            else: adapt = "adapt_diag"

            pm.set_data( { "kappa": kappa } )
            print("Kappa: " + str(kappa) )
            
            initialPoint = None
            if hmcInferenceObject is not None:
                initialPoint = [
                            {var: hmcInferenceObject.posterior[var].isel(chain=chain, draw=-1).values
                            for var in hmcInferenceObject.posterior.data_vars}
                            for chain in range(hmcInferenceObject.posterior.dims["chain"])
                        ]

            hmcInferenceObject = pm.sample(
                initvals = initialPoint,
                init = adapt,
                draws = 1,
                tune = samplerSettings["temperingTuningSamples"],
                cores = samplerSettings["nCores"],
                nuts  = nutsSettings
            )

            inferences.append( hmcInferenceObject )

    initialPoint = [
                        {var: hmcInferenceObject.posterior[var].isel(chain=chain, draw=-1).values
                        for var in hmcInferenceObject.posterior.data_vars}
                        for chain in range(hmcInferenceObject.posterior.dims["chain"])
                    ]

    with lggp.model as m:

        print("Kappa: 1.0")

        print( initialPoint )

        hmcInferenceObject = pm.sample(
            initvals = initialPoint,
            init = "adapt_full",
            draws = samplerSettings["nSamples"],
            tune = samplerSettings["nTuningSteps"],
            cores = samplerSettings["nCores"],
            nuts  = nutsSettings
        )

    inferences.append( hmcInferenceObject )

    return inferences[-1], inferences



def samplePosterior( lggp, inputSettings = None, samplerInputSettings = None):

    data = lggp.data
    model = lggp.model
    
    yData = data["y"]
    nData = yData.shape[0]
    
    settings = pau.getDefaultSettingsPL()
    samplerSettings = pau.getDefaultSamplerSettings()

    if inputSettings is not None:
        settings = pau.setParameters( settings, inputSettings)

    if samplerInputSettings is not None:
        samplerSettings = pau.setParameters( samplerSettings, samplerInputSettings)

    nSamples = settings["nSamples"]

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

                eI = 0.001 * np.diag( np.ones( priorCov.shape[0] ) )
                priorCov = priorCov + eI

                print("Resample: " + str(ii))
                print( e )
                break

    posteriorSamples = mvn( mean = posteriorMean, cov = posteriorCov, size = nSamples)            
    inferenceSampleList.append( posteriorSamples )

    logShapeMean = posteriorMean[ 0:nData ]
    logRateMean = posteriorMean[ nData:2*nData ]

    logShapeCov = posteriorCov[ 0:nData, 0:nData]
    logRateCov = posteriorCov[ nData:2*nData, nData:2*nData]

    posteriorLinearization = {}
    posteriorLinearization["logShape"] = {}
    posteriorLinearization["logRate"] = {}
    posteriorLinearization["logShape"]["mean"] = logShapeMean
    posteriorLinearization["logRate"]["mean"] = logRateMean
    posteriorLinearization["logShape"]["covariance"] = logShapeCov
    posteriorLinearization["logRate"]["covariance"] = logRateCov

    inference, allInferences = __sampler( lggp, posteriorLinearization, settings, samplerSettings)
        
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