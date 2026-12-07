import numpy as np

def simple_self_attention(X: list[list[float]]) -> list[list[float]]:
    """
    Compute context vectors using simple self-attention (no trainable weights).

    Args:
        X: Input embeddings of shape (T, d) as a list of lists.

    Returns:
        Context vectors of shape (T, d) as a list of lists.
    """
    embeddings = np.asarray(X, dtype=float)
    
    #compare every token with every token
    scores = embeddings @ embeddings.T

    #apply softmax separately to each row
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    shares = weights/weights.sum(axis=1, keepdims=True)

    #each token collects a weighted sum of the input embeddings
    context = shares @ embeddings
    return context.tolist()
