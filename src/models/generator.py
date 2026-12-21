import torch
import torch.nn as nn
from src.models.blocks import ResidualBlock, init_weights

class ResNetGenerator(nn.Module):
    def __init__(
        self,
        in_channels=3,
        out_channels=3,
        base_channels=64,
        num_residual_blocks=6
    ):
        super().__init__()

        self.initial_conv = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, base_channels, kernel_size=7, stride=1, padding=0),
            nn.InstanceNorm2d(base_channels),
            nn.ReLU()
        )

        self.downsampling = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(base_channels * 2),
            nn.ReLU(),
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(base_channels * 4),
            nn.ReLU()
        )

        self.residual_blocks = nn.Sequential(
            *[ResidualBlock(base_channels * 4) for _ in range(num_residual_blocks)]
        )

        self.upsampling = nn.Sequential(
            nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(base_channels * 2),
            nn.ReLU(),
            nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(base_channels),
            nn.ReLU()
        )

        self.final_conv = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(base_channels, out_channels, kernel_size=7, stride=1, padding=0),
            nn.Tanh()
        )

        self.model = nn.Sequential(
            self.initial_conv,
            self.downsampling,
            self.residual_blocks,
            self.upsampling,
            self.final_conv
        )

    def forward(self, x):
        return self.model(x)
