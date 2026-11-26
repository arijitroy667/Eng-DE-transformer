import torch
import torch.nn as nn
import math

class ScaledDotProductAttention(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, Q, K, V, mask=None):

        # Get key dimension
        d_k = K.size(-1)

        # Calculate attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1))

        # Scale attention scores
        scores = scores / math.sqrt(d_k)

        # Apply mask if provided
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        # Apply softmax
        attention_weights = torch.softmax(scores, dim=-1)

        # Multiply attention weights with V

        output = torch.matmul(attention_weights, V)

        return output, attention_weights

