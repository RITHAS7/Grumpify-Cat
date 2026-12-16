import torch
import torch.nn as nn
import torch.nn.functional as F
from src.models.blocks import ResidualBlock


x = torch.randn(1, 64, 128, 128)

down1 = nn.Conv2d(
    64, 128,
    kernel_size=3,
    stride=2,
    padding=1
)

down2 = nn.Conv2d(
    128, 256,
    kernel_size=3,
    stride=2,
    padding=1
)

y = down1(x)
z = down2(y)

# print(x.shape)
# print(y.shape)
# print(z.shape)


x = torch.tensor([
    [1.0, 2.0],
    [3.0, 4.0]
]).reshape(1, 1, 2, 2)

nearest = F.interpolate(
    x,
    scale_factor=2,
    mode="nearest"
)

bilinear = F.interpolate(
    x,
    scale_factor=2,
    mode="bilinear",
    align_corners=True
)

# print("Original:")
# print(x)
# print("Nearest:")
# print(nearest)
# print("Bilinear:")
# print(bilinear)

nearest_upsample = nn.Upsample(scale_factor=2, mode="nearest")
conv1 = nn.Conv2d(256,128, kernel_size=3, stride=1, padding=1)
tconv1 = nn.ConvTranspose2d(256,128, kernel_size=3, stride=2, padding=1, output_padding=1)
tconv2 = nn.ConvTranspose2d(128,64, kernel_size=3, stride=2, padding=1, output_padding=1)

# x = torch.randn(1,256,32,32)

# y = conv1(nearest_upsample(x))
z = tconv2(tconv1(z))
# print ("Upsampled:", z.shape)


x = torch.tensor([
    [[[1.0, 2.0],
      [3.0, 4.0]]],

    [[[101.0, 102.0],
      [103.0, 104.0]]]
])

batch_norm = nn.BatchNorm2d(
    1,
    affine=False,
    track_running_stats=False
)

instance_norm = nn.InstanceNorm2d(
    1,
    affine=False,
    track_running_stats=False
)

bn_output = batch_norm(x)
in_output = instance_norm(x)

print(bn_output)
print(in_output)

# Batch normalization statistics
print(bn_output.mean(dim=(0, 2, 3)))

# Instance normalization statistics
print(in_output.mean(dim=(2, 3)))

print(in_output.var(
    dim=(2, 3),
    unbiased=False
))

block = ResidualBlock(256)

x = torch.randn(1, 256, 32, 32)

y = block(x)

assert x.shape == y.shape

x = torch.randn(
    1, 256, 32, 32,
    requires_grad=True
)

y = block(x)

loss = y.square().mean()

loss.backward()

print(x.grad.shape)

with torch.no_grad():
    for parameter in block.parameters():
        parameter.zero_()

    y = block(x)
    assert torch.allclose(x, y), "Residual block should not change the input when parameters are zeroed."