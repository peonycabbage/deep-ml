import numpy as np

def mha_combined_qkv(x, W_qkv, W_out, num_heads):
    """
    Multi-head causal self-attention using a single combined QKV weight matrix.

    Args:
        x: array of shape (batch, num_tokens, d_in)
        W_qkv: array of shape (d_in, 3 * d_out)
        W_out: array of shape (d_out, d_out)
        num_heads: int, number of attention heads (d_out % num_heads == 0)

    Returns:
        Nested list of shape (batch, num_tokens, d_out).
    """
    x = np.asarray(x, dtype=float)
    W_qkv = np.asarray(W_qkv, dtype=float)
    W_out = np.asarray(W_out, dtype=float)


    combined = (x @ W_qkv)
    Q, K, V = np.split(combined, 3, axis=-1)

    query_heads = np.split(Q, num_heads, axis=-1)
    key_heads = np.split(K,num_heads, axis=-1)
    value_heads = np.split(V, num_heads, axis=-1)

    context = []
    
    T = x.shape[1]
    future = np.triu(np.ones((T, T), dtype=bool), k=1) 
   
    for q_head, k_head, v_head in zip(query_heads, key_heads, value_heads):
        s = (q_head @ k_head.swapaxes(-1,-2))/np.sqrt(k_head.shape[-1])
        masked_scores = np.where(future, -np.inf, s)

        weights = np.exp(masked_scores - masked_scores.max(axis=-1, keepdims=True))

        attention = weights/weights.sum(axis=-1, keepdims=True)
        context.append(attention @ v_head)
    combined_context = np.concatenate(context, axis=-1)
    return (combined_context @ W_out).tolist()
        
    
        
