# %%
import sys
import pickle
import numpy as np
import json

from lggp import logGaussianGammaProcess

def main():

    filePath = "./data/argent.json"

    resultPath = filePath.replace( ".json", "-pl-result2.dat")
    resultPath = resultPath.replace( "./data/", "./results/")

    with open( filePath, "rb") as file:
        dataFile = json.load( file )

    nPredictions = 128

    xStar = np.linspace( -0.025, 1.025, nPredictions)
    xStar = xStar[ :, None]

    X = np.array( dataFile["x"] )[::4]
    y = np.array( dataFile["y"] )[::4]

    X = X[ 0:]

    X = X - np.min( X )
    X = X / np.max( X )

    y = 10 * y / np.max( y ) + 1e-10

    X = X[:, None]
    y = y[:, None]

    print( X.shape )
    print( y.shape )

    data = {}
    data["x"] = X
    data["y"] = y

    priors = {}
    priors["shape"] = {}
    priors["rate"] = {}

    priors["shape"] = {}
    priors["shape"]["mean"] = {}
    priors["shape"]["mean"]["mean"] = 1
    priors["shape"]["mean"]["sigma"] = 0.5

    priors["shape"]["length"] = {}
    priors["shape"]["length"]["mean"] = 0.1
    priors["shape"]["length"]["sigma"] = 0.1
    priors["shape"]["length"]["lower"] = 0.001

    priors["rate"]["mean"] = {}
    priors["rate"]["mean"]["mean"] = 3
    priors["rate"]["mean"]["sigma"] = 0.5

    priors["rate"]["length"] = {}
    priors["rate"]["length"]["lower"] = 0.025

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
    hmcSettings["temperingTuningSamples"] = 100

    lggp.pl( settings = plSettings, samplerSettings = hmcSettings)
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