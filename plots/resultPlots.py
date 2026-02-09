import pickle
import plotUtils as plu
import matplotlib.pyplot as plt

dataFilePath = "./data/synthetic.dat"
resultFilePath = "./results/synthetic-pl-result.dat"

dataFile = open( dataFilePath, "rb")
resultFile = open( resultFilePath, "rb")

data = pickle.load( dataFile )
result = pickle.load( resultFile )
theta = data["logGpSettings"]
theta["shape"]["noiseSTD"] = 0.001
theta["rate"]["noiseSTD"] = 0.001

X = data["x"]
plPosterior = result["pl"]["posterior"]
hmcPosterior = result["hmc"]["posterior"]

dataPosterior = {}
dataPosterior["mean"] = {}
dataPosterior["lowerBound"] = {}
dataPosterior["upperBound"] = {}
dataPosterior["mean"]["y"] = data["yDataMean"]
dataPosterior["lowerBound"]["y"] = data["yDataLowerBound"]
dataPosterior["upperBound"]["y"] = data["yDataUpperBound"]

saveFigures = False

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
settings["yLimits"] = [ None, None]
settings["save"] = saveFigures
settings["folder"] = "heteroscedastic"

settings["legendLocation"] = "best"
settings["legend"] = ["$ \\boldsymbol{y} $",
                      ("$ \\mathbb{E}\\left[ \\pi\\left( \\boldsymbol{y}\\mid"
                      "\\boldsymbol{ \\alpha }, \\boldsymbol{\\beta} \\right) \\right]$"),
                      ("$ \\rm{Var}_{90\\%}\\left[ \\pi\\left( \\boldsymbol{y}\\mid"
                      "\\boldsymbol{ \\alpha }, \\boldsymbol{\\beta} \\right) \\right]$")]

settingsShape = settings.copy()
settingsShape["dataMode"] = "line"
settingsShape["log"] = True
settingsShape["yLimits"] = [ None, None]
settingsShape["legend"] = ["$ \\boldsymbol{\\alpha}_{\\mathrm{GT}} $",
                           ("$ \\mathbb{E}\\left[ \\pi\\left( \\boldsymbol{\\alpha}\\mid"
                           "\\boldsymbol{y}  \\right) \\right]$"),
                           ("$ \\rm{Var}_{90\\%}\\left[ \\pi\\left( \\boldsymbol{\\alpha}\\mid"
                           "\\boldsymbol{y}  \\right) \\right]$")]

settingsRate = settings.copy()
settingsRate["dataMode"] = "line"
settingsRate["log"] = True
settingsRate["yLimits"] = [ None, None]
settingsRate["legendLocation"] = "upper left"
settingsRate["legend"] = ["$\\boldsymbol{\\beta}_{\\mathrm{GT}} $",
                          ("$ \\mathbb{E}\\left[ \\pi\\left( \\boldsymbol{\\beta} \\mid"
                          "\\boldsymbol{y}  \\right) \\right]$"),
                          ("$ \\rm{Var}_{90\\%}\\left[ \\pi\\left( \\boldsymbol{\\beta} \\mid"
                          "\\boldsymbol{y}  \\right) \\right]$")]

settingsData = settings.copy()
settingsData["dataMode"] = "scatter"
settingsData["log"] = False
settingsData["yLimits"] = [ None, None]
settingsData["legend"] = ["$ \\boldsymbol{y} $",
                          ("$ \\mathbb{E}\\left[ \\pi\\left( \\boldsymbol{y}\\mid"
                          "\\boldsymbol{ \\alpha }_\\mathrm{GT}, \\boldsymbol{\\beta}_\\mathrm{GT} \\right) \\right]$"),
                          ("$ \\rm{Var}_{90\\%}\\left[ \\pi\\left( \\boldsymbol{y} \\mid"
                          "\\boldsymbol{ \\alpha }_\\mathrm{GT}, \\boldsymbol{\\beta}_\\mathrm{GT} \\right) \\right]$")]


plu.plotSignal( X, data["y"], dataPosterior, "y", settingsData, mode = "data")
plu.plotSignal( X, data["y"], plPosterior, "y", settings)
plu.plotSignal( X, data["shapeProcess"], plPosterior, "shape", settingsShape)
plu.plotSignal( X, data["rateProcess"], plPosterior, "rate", settingsRate)

plu.plotSignal( X, data["y"], hmcPosterior, "y", settings, mode = "hmc")
plu.plotSignal( X, data["shapeProcess"], hmcPosterior, "shape", settingsShape, mode = "hmc")
plu.plotSignal( X, data["rateProcess"], hmcPosterior, "rate", settingsRate, mode = "hmc")

histogramSettings = {}
histogramSettings["figureSize"] = ( 9, 9)
histogramSettings["fontSize"] = 35
histogramSettings["lineWidth"] = 15
histogramSettings["nBins"] = 39
histogramSettings["save"] = saveFigures
histogramSettings["xLimits"] = [ None, None]
histogramSettings["folder"] = "heteroscedastic"

muHistogramSettings = histogramSettings.copy()
muHistogramSettings["xLimits"] = [ None, None]
muHistogramSettings["legend"] = ["$\\mu_{\\alpha, \\mathrm{GT}}$",
                                 "$\\pi\\left( \\mu_\\alpha \\mid \\boldsymbol{y} \\right)$"]

lengthHistogramSettings = histogramSettings.copy()
lengthHistogramSettings["xLimits"] = [ None, None]
lengthHistogramSettings["legend"] = ["$l_{\\alpha, \\mathrm{GT}}$",
                                     "$\\pi\\left( l_\\alpha \\mid \\boldsymbol{y} \\right)$"]

signalHistogramSettings = histogramSettings.copy()
signalHistogramSettings["xLimits"] = [ None, None]
signalHistogramSettings["legend"] = ["$\\sigma_{\\alpha, \\textrm{s}, \\mathrm{GT}}$",
                                     "$\\pi\\left( \\sigma_{\\alpha, \\textrm{s} } \\mid \\boldsymbol{y} \\right)$"]

noiseHistogramSettings = histogramSettings.copy()
noiseHistogramSettings["xLimits"] = [ None, None]
noiseHistogramSettings["legend"] = ["$\\sigma_{\\alpha, \\textrm{e}, \\mathrm{GT}}$",
                                    "$\\pi\\left( \\sigma_{\\alpha, \\textrm{e} } \\mid \\boldsymbol{y} \\right)$"]

plu.plotHistogram( theta["shape"]["mean"], plPosterior, "mu_alpha", muHistogramSettings)
plu.plotHistogram( theta["shape"]["mean"], hmcPosterior, "mu_alpha", muHistogramSettings, mode = "hmc")

plu.plotHistogram( theta["shape"]["lengthScale"], plPosterior, "l_shape", lengthHistogramSettings)
plu.plotHistogram( theta["shape"]["lengthScale"], hmcPosterior, "l_shape", lengthHistogramSettings, mode = "hmc")

plu.plotHistogram( theta["shape"]["signalSTD"], plPosterior, "alphaSignalSTD", signalHistogramSettings)
plu.plotHistogram( theta["shape"]["signalSTD"], hmcPosterior, "alphaSignalSTD", signalHistogramSettings, mode = "hmc")

plu.plotHistogram( theta["shape"]["noiseSTD"], plPosterior, "alphaNoiseSTD", noiseHistogramSettings)
plu.plotHistogram( theta["shape"]["noiseSTD"], hmcPosterior, "alphaNoiseSTD", noiseHistogramSettings, mode = "hmc")

muHistogramSettings = histogramSettings.copy()
muHistogramSettings["xLimits"] = [ None, None]
muHistogramSettings["legend"] = ["$\\mu_{ \\beta, \\mathrm{GT}}$",
                                 "$\\pi\\left( \\mu_\\beta \\mid \\boldsymbol{y} \\right)$"]

lengthHistogramSettings = histogramSettings.copy()
lengthHistogramSettings["xLimits"] = [ None, None]
lengthHistogramSettings["legend"] = ["$l_{ \\beta, \\mathrm{GT}}$",
                                     "$\\pi\\left( l_\\beta \\mid \\boldsymbol{y} \\right)$"]

signalHistogramSettings = histogramSettings.copy()
signalHistogramSettings["xLimits"] = [ None, None]
signalHistogramSettings["legend"] = ["$\\sigma_{\\beta, \\textrm{s}, \\mathrm{GT}}$",
                                     "$\\pi\\left( \\sigma_{\\beta, \\textrm{s} } \\mid \\boldsymbol{y} \\right)$"]

noiseHistogramSettings = histogramSettings.copy()
noiseHistogramSettings["xLimits"] = [ None, None]
noiseHistogramSettings["legend"] = ["$\\sigma_{\\beta, \\textrm{e}, \\mathrm{GT}}$",
                                    "$\\pi\\left( \\sigma_{\\beta, \\textrm{e} } \\mid \\boldsymbol{y} \\right)$"]

plu.plotHistogram( theta["rate"]["mean"], plPosterior, "mu_beta", muHistogramSettings)
plu.plotHistogram( theta["rate"]["mean"], hmcPosterior, "mu_beta", muHistogramSettings, mode = "hmc")

plu.plotHistogram( theta["rate"]["lengthScale"], plPosterior, "l_rate", lengthHistogramSettings)
plu.plotHistogram( theta["rate"]["lengthScale"], hmcPosterior, "l_rate", lengthHistogramSettings, mode = "hmc")

plu.plotHistogram( theta["rate"]["signalSTD"], plPosterior, "betaSignalSTD", signalHistogramSettings)
plu.plotHistogram( theta["rate"]["signalSTD"], hmcPosterior, "betaSignalSTD", signalHistogramSettings, mode = "hmc")

plu.plotHistogram( theta["rate"]["noiseSTD"], plPosterior, "betaNoiseSTD", noiseHistogramSettings)
plu.plotHistogram( theta["rate"]["noiseSTD"], hmcPosterior, "betaNoiseSTD", noiseHistogramSettings, mode = "hmc")

plt.show()