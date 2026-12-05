import numpy as np

def chances(scores, temperature):
    # scores: one number per word, higher = more likely
    # temperature: how bold to be (1 = the model as it is)
    # return one chance per word
    scores = np.asarray(scores, dtype=float)

    scaled_scores = scores/temperature
    positive_scores = np.exp(scaled_scores - np.max(scaled_scores))
    return positive_scores/np.sum(positive_scores)
    
