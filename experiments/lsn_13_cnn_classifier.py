import torch
import torch.nn.functional as F

x = torch.tensor(
    [[[1.0, 2.0, 3.0]]],
    requires_grad=True
)

w = torch.tensor(
    [[[1.0, 2.0]]],
    requires_grad=True
)

y = F.conv1d(x, w)

loss = y.sum()
loss.backward()

print("Output:", y)
print("Weight gradients:", w.grad)
print("Input gradients:", x.grad)