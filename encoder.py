import torch
import torch.nn as nn

from multi_head_attention import MultiHeadAttention
from feed_forward import FeedForward

class EncoderLayer(nn.Module):

    def __init__(self, d_model, num_heads, d_ff, dropout):

        super().__init__()

        # Multi-Head Attention
        self.self_attention = MultiHeadAttention(
            d_model,
            num_heads
        )

        # Feed Forward Network
        self.feed_forward = FeedForward(
            d_model,
            d_ff
        )

        # Layer Normalization
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)

        # Dropout
        self.dropout = nn.Dropout(dropout)


    def forward(self, x, src_mask=None):

        # Multi-Head Self-Attention
        attention_output, _ = self.self_attention(  # because it returns a tuple of (output, attention_weights)
            x, x, x, src_mask
        )

        x = self.layer_norm1(x + self.dropout(attention_output))

        # Feed Forward Network
        ff_output = self.feed_forward(x)

        # Residual Connection and Layer Normalization
        x = self.layer_norm2(x + self.dropout(ff_output))

        return x


## ===================================================================
# Encoder Class

class Encoder(nn.Module):

    def __init__(
        self,
        d_model,
        num_heads,
        d_ff,
        num_layers,
        dropout
    ):

        super().__init__()

        # stack multiple encoder layers
        self.layers = nn.ModuleList([
            EncoderLayer(
                d_model,
                num_heads,
                d_ff,
                dropout
            ) 
            for _ in range(num_layers)
        ])


    def forward(self, x, src_mask=None):

        for layer in self.layers:
            x = layer(x, src_mask)

        return x

