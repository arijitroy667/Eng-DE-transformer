import math
import torch
import torch.nn as nn

class TokenEmbedding(nn.Module):

    def __init__(self, vocab_size, d_model, pad_idx):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            d_model,
            padding_idx=pad_idx
        )

        self.d_model = d_model

    def forward(self, x):

        return self.embedding(x) * math.sqrt(self.d_model)

