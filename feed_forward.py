import torch
import torch.nn as nn

class FeedForward(nn.Module):

    def __init__(self, d_model, d_ff):

        super().__init__()

        # First linear layer
        self.linear1 = nn.Linear(d_model, d_ff)

        # Second linear layer
        self.linear2 = nn.Linear(d_ff, d_model)

        # ReLU activation function
        self.relu = nn.ReLU()


    def forward(self, x):

        # First linear transformation
        x = self.linear1(x)

        # Apply ReLU 
        x = self.relu(x)

        # Second linear transformation
        x = self.linear2(x)

        return x


