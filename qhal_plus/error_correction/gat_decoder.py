import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv

class SurfaceCodeGATDecoder(nn.Module):
    def __init__(self, in_channels: int, hidden_dim: int, out_channels: int):
        super(SurfaceCodeGATDecoder, self).__init__()
        self.conv1 = GATv2Conv(in_channels, hidden_dim, heads=4, concat=True)
        self.conv2 = GATv2Conv(hidden_dim * 4, out_channels, heads=1, concat=False)
        self.activation = nn.ELU()

    def forward(self, x, edge_index):
        x = self.activation(self.conv1(x, edge_index))
        return torch.sigmoid(self.conv2(x, edge_index))
