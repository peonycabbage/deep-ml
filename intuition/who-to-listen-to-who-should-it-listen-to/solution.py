import numpy as np

def listen(query, keys):
    # query: what "it" is looking for, [animal, place]
    # keys: one row per word, what each word is, [animal, place]
    # return one share per word: how much "it" listens to it
    query = np.asarray(query, dtype=float)
    keys = np.asarray(keys, dtype=float)
    scores = query @ keys.T
    weights = np.exp(scores - scores.max())
    return (weights / weights.sum()).tolist()