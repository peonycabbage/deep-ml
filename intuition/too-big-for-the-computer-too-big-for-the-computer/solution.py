import math

def chances(scores):
    # scores: one number per option, can be huge or very negative
    # return one chance per option, adding up to 1
    largest = max(scores)
    weights = [math.exp(score - largest) for score in scores]
    total = sum(weights)
    return [weight/total for weight in weights]

