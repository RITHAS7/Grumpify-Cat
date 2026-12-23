import torch
import torch.nn as nn
from itertools import chain

from src.models.generator import ResNetGenerator
from src.models.discriminator import PatchGANDiscriminator
from src.models.blocks import init_weights


class CycleGAN(nn.Module):

    def __init__(self,
                 in_channels=3,
                 out_channels=3,
                 base_channels=64,
                 num_residual_blocks=6):
        super().__init__()

        self.G_AB = ResNetGenerator(in_channels,out_channels,base_channels,num_residual_blocks)
        self.G_BA = ResNetGenerator(in_channels,out_channels,base_channels,num_residual_blocks)

        self.D_A = PatchGANDiscriminator(in_channels,base_channels)
        self.D_B = PatchGANDiscriminator(in_channels,base_channels)

        self.apply(init_weights)

    def translate(self, image, direction):

        if direction == "A2B":
            return self.G_AB(image)

        if direction == "B2A":
            return self.G_BA(image)

        raise ValueError("Invalid translation direction")

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# model = CycleGAN().to(device)

