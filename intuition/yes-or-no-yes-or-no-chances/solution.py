import numpy as np

def chance_yes(score):
    # score: one number, positive leans yes, negative leans no
    # return the chance of yes
    exp_neg_score = np.exp(-score)
    total = 1 + exp_neg_score
    return 1/total