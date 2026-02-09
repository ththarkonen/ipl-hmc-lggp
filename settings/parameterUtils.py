
def getDefaultSamplerSettings():

    settingsHMC = {}
    settingsHMC["nSamples"] = 1000
    settingsHMC["nTuningSteps"] = 1000

    settingsHMC["nCores"] = 12
    settingsHMC["max_treedepth"] = 10
    settingsHMC["early_max_treedepth"] = 8
    settingsHMC["targetAcceptanceRate"] = 0.95

    settingsHMC["nTemperingSteps"] = 10
    settingsHMC["temperingTuningSamples"] = 100

    return settingsHMC


def getDefaultSettingsPL():

    settingsPosteriorLinearization = {}
    settingsPosteriorLinearization["nSamples"] = 1000
    settingsPosteriorLinearization["nIterations"] = 10
    settingsPosteriorLinearization["nRepeats"] = 1

    return settingsPosteriorLinearization


def setParameters( parameters, inputParameters):

    for key in inputParameters:
        if key not in parameters:
            print("Key: ", key)
            print("is not a valid setting and is ignored.")
            continue

        parameters[key] = inputParameters[key]

    return parameters

if __name__ == "__main__":
    pass