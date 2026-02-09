import pickle
import numpy as np
import json

from lggp import logGaussianGammaProcess

def main():

    filePath = "./data/stiffness.json"

    resultPath = filePath.replace( ".json", "-plex-result.dat")
    resultPath = resultPath.replace( "./data/", "./results/")

    with open( filePath, "rb") as file:
        dataFile = json.load( file )

    nPredictions = 128

    xStar = np.linspace( -0.025, 1.025, nPredictions)
    xStar = xStar[ :, None]

    X = np.array( dataFile["x"] )
    y = np.array( dataFile["y"] )

    X = X[ 0:]

    X = X - np.min( X )
    X = X / np.max( X )

    X = X[:, None]
    y = y[:, None]

    print( X.shape )
    print( y.shape )

    data = {}
    data["x"] = X
    data["y"] = y

    priors = {}

    lggp = logGaussianGammaProcess( data = data, priors = priors)

    plSettings = {}
    plSettings["nSamples"] = 10000
    plSettings["nIterations"] = 10

    hmcSettings = {}
    hmcSettings["nSamples"] = 10
    hmcSettings["nTuningSteps"] = 10

    hmcSettings["max_treedepth"] = 8
    hmcSettings["early_max_treedepth"] = 8
    hmcSettings["targetAcceptanceRate"] = 0.99

    hmcSettings["nTemperingSteps"] = 3
    hmcSettings["temperingTuningSamples"] = 10

    lggp.plex( settings = plSettings, samplerSettings = hmcSettings)
    #lggp.samplePosteriorPredictive( xStar, mode = "pl")

    hmcSettings = {}
    hmcSettings["nSamples"] = 10
    hmcSettings["nTuningSteps"] = 10
    hmcSettings["max_treedepth"] = 8
    hmcSettings["early_max_treedepth"] = 8
    hmcSettings["targetAcceptanceRate"] = 0.99

    lggp.hmc( settings = hmcSettings )

    with open( resultPath, "wb+") as file:
        pickle.dump( lggp.results, file, pickle.HIGHEST_PROTOCOL)

if __name__ == "__main__":
    main()