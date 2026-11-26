import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):

    def __init__(self, d_model, max_len=5000):

        super().__init__()

        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)

        # Create position values
        position = torch.arange(0,max_len).unsqueeze(1)

        # Calculate division term
        div_term = torch.exp(
            torch.arange(0,d_model,2)*(-math.log(10000.0)/d_model)
        )

        # Apply sine to even dimensions
        pe[:,0::2] = torch.sin(position*div_term)

        # Apply cosine to odd dimensions
        pe[:,1::2] = torch.cos(position*div_term)

        # Add batch dimension
        pe = pe.unsqueeze(0);

        # Regiser positional encoding
        self.register_buffer("pe", pe)


    def forward(self, x):
        seq_len = x.size(1)

        x = x + self.pe[:, :seq_len, :]

        return x

