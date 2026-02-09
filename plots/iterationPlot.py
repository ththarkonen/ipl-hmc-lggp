import pickle
import numpy as np
import plots.plotUtils as plu

dataFile = open( "./data/synthetic.dat", "rb")
resulFileName = ""
resultFile = open(f"./results/{resulFileName}", "rb")

data = pickle.load( dataFile )
result = pickle.load( resultFile )
theta = data["logGpSettings"]
theta["shape"]["noiseSTD"] = 0.001
theta["rate"]["noiseSTD"] = 0.001

X = data["x"]

settings = {}
settings["figureSize"] = ( 16, 9)
settings["fontSize"] = 35

settings["lineWidth"] = 2
settings["markerSize"] = 150
settings["lineWidth"] = [ 5, 3]
settings["dataMode"] = "scatter"

settings["xLabel"] = "$x$"
settings["yLabel"] = "$y$"
settings["log"] = False
settings["yLimits"] = [ None, 200]
settings["save"] = False
settings["folder"] = "iterations"

settings["legendLocation"] = "best"
settings["legend"] = ["$ \\boldsymbol{y} $",
                      ("$ \\mathbb{E}\\left[ \\pi\\left( \\boldsymbol{y}\\mid"
                      "\\boldsymbol{ \\alpha }, \\boldsymbol{\\beta} \\right) \\right]$"),
                      ("$ \\rm{Var}_{90\\%}\\left[ \\pi\\left( \\boldsymbol{y}\\mid"
                      "\\boldsymbol{ \\alpha }, \\boldsymbol{\\beta} \\right) \\right]$")]

settingsShape = settings.copy()
settingsShape["dataMode"] = "line"
settingsShape["log"] = True
settingsShape["yLimits"] = [ -1.5, 5.5]
settingsShape["legend"] = ["$ \\boldsymbol{\\alpha}_{\\mathrm{GT}} $",
                           ("$  \\boldsymbol{m}_\\alpha^{(t)} $"),
                           ("$  \\boldsymbol{P}_{\\alpha, 90\\%}^{(t)} $")]

iterationSamples = result["pl"]["inference"]

tempPosterior = {}
tempPosterior["mean"] = {}
tempPosterior["lowerBound"] = {}
tempPosterior["upperBound"] = {}


for ii, samples in enumerate( iterationSamples ):

    logShapeSamples = samples[:,0:128]
    shapeSamples = np.exp( logShapeSamples )

    lowerBound = np.quantile( shapeSamples, 0.05, axis = 0)
    upperBound = np.quantile( shapeSamples, 0.95, axis = 0)
    mean = np.quantile( shapeSamples, 0.50, axis = 0)
        
    settingsShape["legend"] = ["$ \\boldsymbol{\\alpha}_{\\mathrm{GT}} $",
                            ("$  \\boldsymbol{m}_\\alpha^{(" + ii + ")} $"),
                            ("$  \\boldsymbol{P}_{\\alpha, 90\\%}^{(" + ii + ")} $")]

    index = str( ii )
    key = "shape_iteration_" + index
    tempPosterior["mean"][ key ] = mean
    tempPosterior["lowerBound"][ key ] = lowerBound
    tempPosterior["upperBound"][ key ] = upperBound

    plu.plotSignal( X, data["shapeProcess"], tempPosterior, key, settingsShape)
