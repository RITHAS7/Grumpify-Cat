import torch
import torch.nn as nn

class PatchGANDiscriminator(nn.Module):
    def __init__(
        self,
        in_channels=3,
        base_channels=64
    ):
        super().__init__()

        self.model = nn.Sequential(
            nn.Conv2d(in_channels,base_channels,4,2,1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(base_channels,base_channels * 2,4,2,1),
            nn.InstanceNorm2d(base_channels * 2),
            nn.LeakyReLU(0.2),
            nn.Conv2d(base_channels * 2, base_channels * 4, 4,2,1),
            nn.InstanceNorm2d(base_channels * 4),
            nn.LeakyReLU(0.2),
            nn.Conv2d(base_channels * 4, base_channels * 8, 4,1,1),
            nn.InstanceNorm2d(base_channels * 8),
            nn.LeakyReLU(0.2),
            nn.Conv2d(base_channels * 8, 1,4,1,1)
        )

    def forward(self, x):
        return self.model(x)

    