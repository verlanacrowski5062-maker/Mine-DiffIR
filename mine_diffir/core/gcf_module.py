import torch
import torch.nn.functional as F
from torch import nn


class GatedAttentionFusion(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        
        self.gate_generator = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels * 2, 3, padding=1, groups=in_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels * 2, 2, 1),
            nn.Softmax(dim=1)
        )
        
    def forward(self, noise, condition):
        concatenated = torch.cat((noise, condition), dim=1)
        gate_weights = self.gate_generator(concatenated)
        
        gated_noise = gate_weights[:, 0:1] * noise
        gated_condition = gate_weights[:, 1:2] * condition
        
        return torch.cat((gated_noise, gated_condition), dim=1)