import torch
import torch.nn as nn

from multi_head_attention import MultiHeadAttention
from feed_forward import FeedForward

class DecoderLayer(nn.Module):

    def __init__(self, d_model, num_heads, d_ff, dropout):

        super().__init__()

        # Masked Multi-Head Self-Attention
        self.self_attention = MultiHeadAttention(
            d_model,
            num_heads
        )

        # Encoder-Decoder Cross-Attention
        self.cross_attention = MultiHeadAttention(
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
        self.layer_norm3 = nn.LayerNorm(d_model)

        # Dropout
        self.dropout = nn.Dropout(dropout)


    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):

        # 1. Masked Multi-Head Self-Attention
        self_attention_output, _ = self.self_attention(
            x, x, x, tgt_mask
        )

        # Residual Connection + Layer Normalization
        x = self.layer_norm1(x + self.dropout(self_attention_output))

        # 2. Multi-Head Attention over Encoder's output
        cross_attention_output, _ = self.cross_attention(
            x, encoder_output, encoder_output, src_mask
        )

        # Residual Connection + Layer Normalization
        x = self.layer_norm2(x + self.dropout(cross_attention_output))

        # 3. Feed Forward Network
        ff_output = self.feed_forward(x)

        # Residual Connection + Layer Normalization
        x = self.layer_norm3(x + self.dropout(ff_output))

        return x

#====================================================================
# Decoder Class

class Decoder(nn.Module):

    def __init__(
        self,
        d_model,
        num_heads,
        d_ff,
        num_layers,
        dropout
    ):

        super().__init__()

        # Stack multiple Decoder layers
        self.layers = nn.ModuleList([
            DecoderLayer(
                d_model,
                num_heads,
                d_ff,
                dropout
            )
            for _ in range(num_layers)
        ])


    def forward(
        self,
        x,
        encoder_output,
        src_mask=None,
        tgt_mask=None
    ):

        # Pass through every Decoder layer
        for layer in self.layers:

            x = layer(
                x,
                encoder_output,
                src_mask,
                tgt_mask
            )

        return x
