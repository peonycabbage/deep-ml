def estimate(match, quotes, k):
    # match: how well this house fits each appraiser's area (a numpy array, adding up to 1)
    # quotes: the price each appraiser would give, in $k (a numpy array)
    # k: how many appraisers the budget lets you call
    # return the firm's price for the house, in $k
    
    pairs = list(zip(match, quotes))
    pairs.sort(key=lambda pair: pair [0], reverse=True )
    selected = pairs[:k]

    weighted_total = 0
    total_weight = 0
    for score, quote in selected:
        weighted_total += score * quote
        total_weight += score
    return weighted_total / total_weight