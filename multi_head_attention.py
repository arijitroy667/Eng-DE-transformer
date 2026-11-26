import torch
import torch.nn as nn

from attention import ScaledDotProductAttention

class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, num_heads):

        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads

        # check whether dimensions are divisible
        assert d_model % num_heads == 0

        # Dimension of each attention head
        self.d_k = d_model // num_heads

        # Linear layers for Q, K, V
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)

        # Final output projection
        self.W_o = nn.Linear(d_model, d_model)

        # Scaled Dot-Product Attention
        self.attention = ScaledDotProductAttention()


    def forward(self, Q, K, V, mask=None):

        batch_size = Q.size(0)

        # Linear projections
        Q = self.W_q(Q)  
        K = self.W_k(K)  
        V = self.W_v(V) 

        # Split into multiple heads
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)  # (batch_size, num_heads, seq_len, d_k)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)  # (batch_size, num_heads, seq_len, d_k)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)  # (batch_size, num_heads, seq_len, d_k)

        # Apply scaled dot-product attention
        output, attention_weights = self.attention(
            Q,K,V,mask
        )

        # Combine attention heads
        output = output.transpose(1, 2).contiguous()

        output = output.view(batch_size, -1, self.d_model)

        # Final linear projection
        output = self.W_o(output)

        return output, attention_weights

