import numpy as np

def batched_causal_self_attention(X, W_query, W_key, W_value):
    """
    Batched causal self-attention.

    Args:
        X: nested list of shape (B, T, d_in)
        W_query, W_key, W_value: nested lists of shape (d_in, d_out)

    Returns:
        Nested list of shape (B, T, d_out) -- the context vectors.
    """
    X = np.asarray(X, dtype=float)
    W_q = np.asarray(W_query, dtype=float)
    W_k = np.asarray(W_key, dtype=float)
    W_v = np.asarray(W_value, dtype=float)

    Q = (X @ W_q)
    K = (X @ W_k)
    V = (X @ W_v)

    masked_scores = (Q @ K.swapaxes(-1, -2)) / np.sqrt(K.shape[-1])

    #block keys that come after the W_query
    #np.triu keeps the upper triangle of a matrix and sets entries below its cutoff to zero (False for a boolean matrix). With k=1, the cutoff starts one diagonal above the main diagonal, so only entries strictly above the main diagonal stay True.
    T = X.shape[1]
    future = np.triu(np.ones((T, T), dtype=bool), k=1)
    masked_scores = np.where(future, -np.inf, masked_scores )

    weights = np.exp(masked_scores - masked_scores.max(axis=-1, keepdims=True))
    attention =  weights/weights.sum(axis=-1, keepdims=True)

    return (attention @ V).tolist()
    
