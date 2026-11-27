import torch
import torch.nn as nn

from embeddings import TokenEmbedding
from positional_encoding import PositionalEncoding
from encoder import Encoder
from decoder import Decoder


class Transformer(nn.Module):

    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        src_pad_idx,
        tgt_pad_idx,
        d_model=512,
        num_heads=8,
        d_ff=2048,
        num_layers=6,
        dropout=0.1,
        max_len=5000
    ):

        super().__init__()

        # Store padding indices
        self.src_pad_idx = src_pad_idx
        self.tgt_pad_idx = tgt_pad_idx

        # English Embedding
        self.src_embedding = TokenEmbedding(
            src_vocab_size, 
            d_model,
            src_pad_idx
        )

        # German Embedding
        self.tgt_embedding = TokenEmbedding(
            tgt_vocab_size, 
            d_model,
            tgt_pad_idx
        )

        # Positional Encoding
        self.positional_encoding = PositionalEncoding(
            d_model,
            max_len
        )

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Encoder
        self.encoder = Encoder(
            d_model,
            num_heads,
            d_ff,
            num_layers,
            dropout
        )

        # Decoder
        self.decoder = Decoder(
            d_model,
            num_heads,
            d_ff,
            num_layers,
            dropout
        )

        # Final Output Projection
        self.fc_out = nn.Linear(
            d_model,
            tgt_vocab_size
        )

    def create_src_mask(self, src):

        # Ignore english padding tokens
        src_mask = (src != self.src_pad_idx)

        # Add dimensions for broadcasting
        src_mask = src_mask.unsqueeze(1).unsqueeze(2)

        return src_mask

    def create_tgt_mask(self, tgt):

        batch_size = tgt.size(0)
        seq_len = tgt.size(1)

        # Target padding mask
        tgt_padding_mask = (tgt != self.tgt_pad_idx).unsqueeze(1).unsqueeze(2)

        # causal mask
        causal_mask = torch.tril(
            torch.ones(
                seq_len,
                seq_len,
                device=tgt.device,
                dtype=torch.bool
            )
        )

        causal_mask = causal_mask.unsqueeze(0).unsqueeze(1)

        # Combine both masks
        tgt_mask = tgt_padding_mask & causal_mask

        return tgt_mask


    def forward(self, src, tgt):

        # Create masks
        src_mask = self.create_src_mask(src)
        tgt_mask = self.create_tgt_mask(tgt)

        # Embedding + Positional Encoding
        src = self.src_embedding(src)
        src = self.positional_encoding(src)
        src = self.dropout(src)

        # Pass through Encoder
        encoder_output = self.encoder(src, src_mask)

        # German Embedding + Positional Encoding
        tgt = self.tgt_embedding(tgt)
        tgt = self.positional_encoding(tgt)
        tgt = self.dropout(tgt)

        # Pass through Decoder
        decoder_output = self.decoder(tgt, encoder_output, src_mask, tgt_mask)

        # Convert Decoder output to vocabulary size
        output = self.fc_out(decoder_output)

        return output
    