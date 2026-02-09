import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mc
from matplotlib.ticker import MaxNLocator

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "Helvetica",
    "text.latex.preamble": r'\usepackage{amsmath}\usepackage{amssymb}\usepackage{amsfonts}'
})


def plotTrue( x, signal, posterior, variable, settings):

    plt.rcParams.update({
        "font.size": settings["fontSize"],
    })

    if settings["log"]:
        signal = np.log( signal )

    fig = plt.figure( figsize = settings["figureSize"] )
    ax = fig.gca()

    if settings["dataMode"] == "scatter":
        hData = ax.scatter( x, signal, label = "$a$")
        hData.set_sizes( [ settings["markerSize"] ] )
    else:
        hData = ax.plot( x, signal, label = "a")[0]
        hData.set( linewidth = settings["lineWidth"][0] )

    hData.zorder = 11

    hLeg = ax.legend( labels = settings["legend"] )
    hLeg.set_loc( settings["legendLocation"] )

    xLabel = ax.set_xlabel( settings["xLabel"] )
    
    ax.autoscale( enable = True, axis = 'x', tight = True)
    ax.set_ylim( bottom = settings["yLimits"][0] )
    ax.set_ylim( top = settings["yLimits"][1] )

    if settings["save"]:
        filePathPDF = "./pics/" + settings["folder"] + "/pdf/" + variable + ".pdf"
        filePathPNG = "./pics/" + settings["folder"] + "/png/" + variable + ".png"
        plt.savefig( filePathPDF, dpi = 300, bbox_inches = "tight")
        plt.savefig( filePathPNG, dpi = 300, bbox_inches = "tight")


def plotSignal( x, signal, posterior, variable, settings, mode = "pl"):

    plt.rcParams.update({
        "font.size": settings["fontSize"],
    })

    m = posterior["mean"][ variable ]
    lb = posterior["lowerBound"][ variable ]
    ub = posterior["upperBound"][ variable ]

    if settings["log"]:
        signal = np.log( signal )
        m = np.log( m )
        lb = np.log( lb )
        ub = np.log( ub )

    fig = plt.figure( figsize = settings["figureSize"] )
    ax = fig.gca()

    if settings["dataMode"] == "scatter":
        hData = ax.scatter( x, signal, label = "$a$", zorder = 11)
        hData.set_sizes( [ settings["markerSize"] ] )
    else:
        hData = ax.plot( x, signal, label = "a")[0]
        hData.set( linewidth = settings["lineWidth"][0] )

    hMedian = ax.plot( x, m, label = "b")[0]
    hInterval = ax.fill_between( x[:,0], lb, ub, label = "c")

    hMedian.set( linewidth = settings["lineWidth"][1] )
    hMedian.set( color = "black" )

    hInterval.set( facecolor = "black")
    hInterval.set( alpha = 0.25 )

    hInterval.zorder = 1
    hData.zorder = 2
    hMedian.zorder = 3

    if np.isnan( signal ).any():
        legendStrings = settings["legend"][1:].copy()
    else:
        legendStrings = settings["legend"]

    hLeg = ax.legend( legendStrings )
    hLeg.set_loc( settings["legendLocation"] )

    xLabel = ax.set_xlabel( settings["xLabel"] )
    
    ax.autoscale( enable = True, axis = 'x', tight = True)
    ax.set_ylim( bottom = settings["yLimits"][0] )
    ax.set_ylim( top = settings["yLimits"][1] )

    if settings["save"]:
        filePathPDF = "./pics/" + settings["folder"] + "/pdf/" + variable + "_" + mode + ".pdf"
        filePathPNG = "./pics/" + settings["folder"] + "/png/" + variable + "_" + mode + ".png"
        plt.savefig( filePathPDF, dpi = 300, bbox_inches = "tight")
        plt.savefig( filePathPNG, dpi = 300, bbox_inches = "tight")


def plotHistogram( thetaTrue, posterior, variable, settings, mode = "pl"):

    samples = posterior["samples"][ variable ]

    plt.rcParams.update({
        "font.size": settings["fontSize"],
    })

    fig = plt.figure( figsize = settings["figureSize"] )
    ax = fig.gca()

    hPosterior = ax.hist( samples, bins = settings["nBins"], density = True)
    
    for thispatch in hPosterior[-1]:
        thispatch.set_facecolor("black")
        thispatch.set_alpha(0.35)

    if thetaTrue is not np.nan:
        hTrue = ax.axvline( thetaTrue )
        hTrue.set_linewidth( settings["lineWidth"] )

    if thetaTrue is np.nan:
        legendStrings = settings["legend"][1:].copy()
    else:
        legendStrings = settings["legend"]

    ax.legend( labels = legendStrings )
    ax.autoscale( enable = True, axis = 'x', tight = True)
    ax.set_xlim( left = settings["xLimits"][0], right = settings["xLimits"][1] )
    ax.set_ylim( top = 1.35 * ax.get_ylim()[1] )

    ax.set_yticks([])
    ax.xaxis.set_major_locator(MaxNLocator( nbins = 4, prune = 'both'))

    if settings["save"]:
        filePathPDF = "./pics/" + settings["folder"] + "/pdf/" + variable + "_" + mode + ".pdf"
        filePathPNG = "./pics/" + settings["folder"] + "/png/" + variable + "_" + mode + ".png"
        plt.savefig( filePathPDF, dpi = 300, bbox_inches = "tight")
        plt.savefig( filePathPNG, dpi = 300, bbox_inches = "tight")

if __name__ == "__main__":
    pass