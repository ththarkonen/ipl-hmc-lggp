import pickle
import numpy as np

from lggp import logGaussianGammaProcess

def main():
    
    filePath = "./data/synthetic.dat"

    resultPath = filePath.replace( ".dat", "-plex-result.dat")
    resultPath = resultPath.replace( "./data/", "./results/")

    with open( filePath, "rb") as file:
        dataFile = pickle.load( file )

    nPredictions = 128

    xStar = np.linspace( -0.025, 1.025, nPredictions)
    xStar = xStar[ :, None]

    X = dataFile["x"]
    y = dataFile["y"]

    data = {}
    data["x"] = X
    data["y"] = y

    priors = {}
    priors["shape"] = {}
    priors["rate"] = {}

    priors["shape"]["mean"] = {}
    priors["shape"]["mean"]["mean"] = 2
    priors["shape"]["mean"]["sigma"] = 1

    priors["rate"]["mean"] = {}
    priors["rate"]["mean"]["mean"] = 1
    priors["rate"]["mean"]["sigma"] = 0.5

    priors["rate"]["length"] = {}
    priors["rate"]["length"]["lower"] = 0.25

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