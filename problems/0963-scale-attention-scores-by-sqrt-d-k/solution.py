import numpy as np

def scaled_attention_weights(Q: np.ndarray, K: np.ndarray) -> list:
    """
    Compute scaled dot-product attention weights.

    Args:
        Q: (n_q, d_k) query matrix
        K: (n_k, d_k) key matrix

    Returns:
        Attention weights of shape (n_q, n_k) as a nested list,
        each entry rounded to 4 decimal places.
    """
    query = np.asarray(Q, dtype=float)
    keys = np.asarray(K, dtype=float)
    #scaled attention
    scores = (query @ keys.T) / np.sqrt(keys.shape[1]) 

    #softmax
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    attn_weights = weights/weights.sum(axis=1, keepdims=True)

    return np.round(attn_weights, 4).tolist()