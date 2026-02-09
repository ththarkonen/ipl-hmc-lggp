def getDefaultPriors():

    priors = {}
    priors["shape"] = {}
    priors["rate"] = {}

    priors["shape"]["mean"] = {}
    priors["rate"]["mean"] = {}

    priors["shape"]["length"] = {}
    priors["rate"]["length"] = {}

    priors["shape"]["signal"] = {}
    priors["rate"]["signal"] = {}

    priors["shape"]["noise"] = {}
    priors["rate"]["noise"] = {}

    priors["shape"]["mean"]["mean"] = 4
    priors["shape"]["mean"]["sigma"] = 1

    priors["rate"]["mean"]["mean"] = 4
    priors["rate"]["mean"]["sigma"] = 1

    priors["shape"]["length"]["mean"] = 0.1
    priors["shape"]["length"]["sigma"] = 0.2
    priors["shape"]["length"]["lower"] = 0.01

    priors["rate"]["length"]["mean"] = 0.5
    priors["rate"]["length"]["sigma"] = 0.2
    priors["rate"]["length"]["lower"] = 0.25

    priors["shape"]["signal"]["sigma"] = 0.5
    priors["rate"]["signal"]["sigma"] = 0.5

    priors["shape"]["noise"]["sigma"] = 0.001
    priors["rate"]["noise"]["sigma"] = 0.001

    return priors


def setPriors( priors, inputPriors):

    if inputPriors is None:
        return priors

    for ii in inputPriors:
        for jj in inputPriors[ii]:
            for kk in inputPriors[ii][jj]:

                if kk not in priors[ii][jj]:
                    print("Key: ", ii, jj, kk)
                    print("is not a valid prior settings and is ignored.")
                    continue

                priors[ii][jj][kk] = inputPriors[ii][jj][kk]

    return priors

if __name__ == "__main__":
    pass