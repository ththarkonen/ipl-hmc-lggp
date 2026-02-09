import pymc as pm
import arviz as az
import numpy as np

rng = np.random.default_rng()

def drawGP( X, theta):

    mean = theta[0]
    lengthScale = theta[1]
    signalSTD = theta[2]

    nData = len( X )

    cov = signalSTD**2 * pm.gp.cov.ExpQuad( 1, lengthScale)
    # Add white noise to stabilise
    cov += pm.gp.cov.WhiteNoise( 1e-6 )

    K = cov( X ).eval()
    mu = mean * np.ones( nData )
    dist = pm.MvNormal.dist( mu = mu, cov = K, shape = K.shape[0])

    y = pm.draw( dist, draws = 1).T
    return y


def drawData( X, logGpSettings, nSamples = 10000):

    nData = X.shape[0]

    logShapeMean = logGpSettings["shape"]["mean"]
    logShapeLengthScale = logGpSettings["shape"]["lengthScale"]
    logShapeSignalSTD = logGpSettings["shape"]["signalSTD"]

    logRateMean = logGpSettings["rate"]["mean"]
    logRateLengthScale = logGpSettings["rate"]["lengthScale"]
    logRateSignalSTD = logGpSettings["rate"]["signalSTD"]

    thetaLogShape = ( logShapeMean, logShapeLengthScale, logShapeSignalSTD)
    thetaLogRate = ( logRateMean, logRateLengthScale, logRateSignalSTD)

    logShapeProcess = drawGP( X, thetaLogShape)
    logRateProcess = drawGP( X, thetaLogRate)

    shapeProcess = np.exp( logShapeProcess )
    rateProcess = np.exp( logRateProcess )

    y = rng.gamma( shapeProcess, 1 / rateProcess)
    y = y[ :, None]

    sampleDims = ( nData, nSamples)
    ySamples = np.zeros( sampleDims )
    
    for ii in range( nSamples - 1 ):
        
        ySample_ii = rng.gamma( shapeProcess, 1 / rateProcess)
        ySamples[ :, ii] = ySample_ii

    yMean = np.mean( ySamples.T, axis = 0)
    yMedian = np.median( ySamples.T, axis = 0)
    yLowerBound = np.quantile( ySamples.T, q = 0.05, axis = 0)
    yUpperBound = np.quantile( ySamples.T, q = 0.95, axis = 0)

    result = {}
    result["shapeProcess"] = shapeProcess
    result["rateProcess"] = rateProcess
    result["logShapeProcess"] = logShapeProcess
    result["logRateProcess"] = logRateProcess

    result["y"] = {}
    result["y"]["data"] = y
    result["y"]["mean"] = yMean
    result["y"]["median"] = yMedian
    result["y"]["lowerBound"] = yLowerBound
    result["y"]["upperBound"] = yUpperBound

    return result

    
def getSamples( variableName, inferenceObject, group = "posterior"):

    hmcSamples = az.extract( inferenceObject, group = group, var_names = variableName).transpose("sample", ...)
    return hmcSamples.data


def computeStandardEstimates( samples ):

    meanEstimate = np.mean( samples, axis = 0)
    medianEstimate = np.median( samples, axis = 0)

    lowerBound = np.quantile( samples, 0.05, axis = 0)
    upperBound = np.quantile( samples, 0.95, axis = 0)

    estimates = ( meanEstimate, medianEstimate, lowerBound, upperBound)
    return estimates


def computeQuantile( samples, percentile):

    sampleQuantile = np.quantile( samples, percentile, axis = 0)
    return sampleQuantile

if __name__ == "__main__":
    pass