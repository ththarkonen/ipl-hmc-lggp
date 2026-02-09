import numpy as np
import pickle
import inference.sampleUtils as sau
import matplotlib.pyplot as plt

nData = 128

X = np.linspace( 0, 1, nData)
X = X[ :, None]

logGpSettings = {}
logGpSettings["shape"] = {}
logGpSettings["shape"]["mean"] = 2
logGpSettings["shape"]["lengthScale"] = 0.05
logGpSettings["shape"]["signalSTD"] = 1

logGpSettings["rate"] = {}
logGpSettings["rate"]["mean"] = 1
logGpSettings["rate"]["lengthScale"] = 0.5
logGpSettings["rate"]["signalSTD"] = 1

dataSample = sau.drawData( X, logGpSettings)

y = dataSample["y"]["data"]
shapeProcess = dataSample["shapeProcess"]
rateProcess = dataSample["rateProcess"]
logShapeProcess = dataSample["logShapeProcess"]
logRateProcess = dataSample["logRateProcess"]

yDataMean = dataSample["y"]["mean"]
yDataLowerBound = dataSample["y"]["lowerBound"]
yDataUpperBound = dataSample["y"]["upperBound"]

fig = plt.figure(figsize=(10, 4))
ax = fig.gca()
plt.scatter( X, y)
plt.plot( X, yDataMean)
plt.plot( X, yDataLowerBound)
plt.plot( X, yDataUpperBound)

fig = plt.figure(figsize=(10, 4))
ax = fig.gca()
plt.plot( X, shapeProcess)
fig = plt.figure(figsize=(10, 4))
ax = fig.gca()
plt.plot( X, rateProcess)
plt.show()

syntheticData = {}
syntheticData["x"] = X
syntheticData["y"] = y
syntheticData["shapeProcess"] = shapeProcess
syntheticData["rateProcess"] = rateProcess
syntheticData["logShapeProcess"] = logShapeProcess
syntheticData["logRateProcess"] = logRateProcess
syntheticData["logGpSettings"] = logGpSettings
syntheticData["yDataMean"] = yDataMean
syntheticData["yDataLowerBound"] = yDataLowerBound
syntheticData["yDataUpperBound"] = yDataUpperBound

filePath = './data/generated-synthetic-lggp-data.dat'
with open( filePath, 'wb') as file:
    pickle.dump( syntheticData, file)