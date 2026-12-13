import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        # TODO: store d_head, create q/k/v/out projections (all bias=False)
        if num_heads <=0 or d_model % num_heads !=0:
            raise ValueError("num_heads must be positive and divide d_model evenly")
        
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)        

    def forward(self, x, mask=None):
        # x: (B, T, d_model); mask: (T, T) of 0 and -inf, or None
        # TODO: project, reshape into heads, scaled dot-product, mask, softmax, combine, reshape back, out_proj
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        query_heads = Q.chunk(self.num_heads, dim=-1)
        key_heads = K.chunk(self.num_heads, dim=-1)
        value_heads = V.chunk(self.num_heads, dim=-1)

        outputs = []

        for q, k, v in zip(query_heads, key_heads, value_heads):
            scores = ((q @ k.transpose(-2, -1)) /self.d_head ** 0.5)
            if mask is not None:
                scores = scores + mask
            weights = torch.softmax(scores, dim=-1)
            outputs.append(weights @ v)
        combined = torch.cat(outputs, dim=-1)
        return self.out_proj(combined)