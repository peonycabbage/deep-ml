import torch

def kv_cache_attention_step(x_new: torch.Tensor, W_Q: torch.Tensor, W_K: torch.Tensor, W_V: torch.Tensor, cache: tuple) -> tuple:
    """
    Perform a single attention step with KV caching.
    
    Args:
        x_new: New token embedding, shape (d_model,)
        W_Q: Query projection matrix, shape (d_model, d_k)
        W_K: Key projection matrix, shape (d_model, d_k)
        W_V: Value projection matrix, shape (d_model, d_v)
        cache: Tuple (K_cache, V_cache) of tensors or None if first step
    
    Returns:
        Tuple (output, updated_cache) where output is shape (d_v,)
        and updated_cache is (K_new, V_new)
    """
    Q = (x_new @ W_Q)
    K = (x_new @ W_K)
    V = (x_new @ W_V)
    
    if cache is None:
        cache = (K.unsqueeze(0), V.unsqueeze(0))
    else:
        K_cache, V_cache = cache
        K_cache = torch.cat((K_cache, K.unsqueeze(0)), dim=0)
        V_cache = torch.cat((V_cache, V.unsqueeze(0)), dim=0)
        cache = (K_cache, V_cache)

    K_cache, V_cache = cache
    scores = (Q @ K_cache.T) / (Q.shape[-1] ** 0.5)
    weights = scores.softmax(dim=-1)
    output = weights @ V_cache
    return output, cache