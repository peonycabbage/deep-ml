import numpy as np

def listen(query, keys, position):
    # query: what the word at `position` is looking for
    # keys: one row per word of the sentence, what each word is
    # position: which word is reading (0 = the first word)
    # return one share per word, future words included
    query = np.asarray(query)
    keys = np.asarray(keys)
   

    scores = (query @ keys[:position+1].T)
    weights = np.exp(scores - scores.max())
    shares = weights/weights.sum()
    return shares.tolist() + [0.0] * (len(keys) - (position + 1))
    
