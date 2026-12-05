import numpy as np

def chances(scores):
    # scores: one number per option, any size, can be negative
    # return one chance per option
    positive_scores = np.exp(scores)
    total = np.sum(positive_scores)
    return positive_scores/total
     