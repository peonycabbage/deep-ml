import numpy as np

def attend(query, keys, values):
    # query: what "it" is looking for
    # keys: one row per word, what each word is
    # values: one row per word, what each word says
    # return one row: what "it" collects
    query = np.asarray(query, dtype=float)
    keys = np.asarray(keys, dtype=float)
    scores = (query @ keys.T) / np.sqrt(keys.shape[1])
    weights = np.exp(scores - scores.max())
    shares = weights /weights.sum()

    values = np.asarray(values, dtype=float)

    return shares @ values
