import torch
import torchvision
import torch.nn as nn
from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import time
from experiments.lsn_08_backpropagation import MLP

from experiments.lsn_07_loss_functions import (
    mse_loss,
    mse_gradient
)
from experiments.lsn_09_gradient_descent import (
    SGD,
    Adam
)

# print("PyTorch:", torch.__version__)
# print("Torchvision:", torchvision.__version__)
# print("PyTorch CUDA:", torch.version.cuda)
# print("CUDA available:", torch.cuda.is_available())

# if torch.cuda.is_available():
#     print("GPU:", torch.cuda.get_device_name(0))
#     print("Compute capability:", torch.cuda.get_device_capability(0))
#     print("Supported architectures:", torch.cuda.get_arch_list())

#     properties = torch.cuda.get_device_properties(0)
#     print("VRAM:", properties.total_memory / 1024**3, "GiB")

# a = torch.randn(1024, 1024, device="cuda")
# b = torch.randn(1024, 1024, device="cuda")

# c = a @ b

# torch.cuda.synchronize()

# print(c.shape)
# print(c.device)
# print("GPU computation successful")

# import torch
# import numpy as np

# x = torch.tensor([
#     [1, 2, 3],
#     [4, 5, 6]
# ], dtype=torch.float32)

# print(x)
# print(x.shape)
# print(x.dtype)
# print(x.device)
# print(x.ndim)

# device = torch.device(
#     "cuda" if torch.cuda.is_available() else "cpu"
# )

# print(device)

# x = torch.randn(3, 4)

# x_gpu = x.to(device)

# print(x.device)
# print(x_gpu.device)

# array = np.array([1, 2, 3], dtype=np.float32)

# tensor = torch.from_numpy(array)

# tensor[0] = 100

# print(array)

# tensor = torch.tensor(array)

# array = tensor.detach().cpu().numpy()

# project_root = Path(__file__).resolve().parent.parent

# domain_a = project_root / "data" / "grumpifycat" / "trainA"

# # image_path = sorted(domain_a.glob("*.jpg"))[0]

# # def preprocess_image(image_path):
# #     with Image.open(image_path) as img:
# #         image = np.array(img.convert("RGB"))

# #     image_float = image.astype(np.float32)
# #     normalized = image_float / 127.5 - 1.0
# #     chw = np.transpose(normalized, (2, 0, 1))
# #     tensor = np.expand_dims(chw, axis=0)

# #     return tensor

# # array = preprocess_image(image_path)
# # tensor = torch.tensor(array, dtype=torch.float32)
# # tensor = tensor.to("cuda")

# # print("Array shape:", array.shape)
# # print("Tensor shape:", tensor.shape)
# # print("Array dtype:", array.dtype)
# # print("Tensor dtype:", tensor.dtype)
# # print("Array device:", "CPU")
# # print("Tensor device:", tensor.device)
# # print("Array ndim:", array.ndim)
# # print("Tensor ndim:", tensor.ndim)
# # print("Array min:", array.min())
# # print("Array max:", array.max())
# # print("Tensor min:", tensor.min().item())
# # print("Tensor max:", tensor.max().item())

# # x = torch.tensor(2.0, requires_grad=True)
# # w = torch.tensor(3.0, requires_grad=True)
# # b = torch.tensor(1.0, requires_grad=True)

# # z = x * w + b
# # loss = z ** 2

# # loss.backward()

# # print(x.grad)
# # print(w.grad)
# # print(b.grad)

# # z = x * w

# # print(z.requires_grad)
# # print(z.grad_fn)


# x = torch.tensor(2.0, requires_grad=True)
# w = torch.tensor(0.5, requires_grad=True)
# b = torch.tensor(0.0, requires_grad=True)
# y = torch.tensor(1.0)

# z = x * w + b
# a = torch.tanh(z)
# z.retain_grad()
# a.retain_grad()

# L = (a - y) ** 2

# L.backward()

# print("dL/da:", a.grad.item())
# print("dL/dz:", z.grad.item())
# print("dL/dw:", w.grad.item())
# print("dL/db:", b.grad.item())

# z.detach_()

# z = x * w + b
# a = torch.tanh(z)
# z.retain_grad()
# a.retain_grad()

# L = (a - y) ** 2

# L.backward()

# print("dL/da:", a.grad.item())
# print("dL/dz:", z.grad.item())
# print("dL/dw:", w.grad.item())
# print("dL/db:", b.grad.item())

# w.grad.zero_()
# b.grad.zero_()
# a.grad.zero_()
# z.grad.zero_()

# z = x * w + b
# a = torch.tanh(z)
# z.retain_grad()
# a.retain_grad()

# L = (a - y) ** 2

# L.backward()

# print("dL/da:", a.grad.item())
# print("dL/dz:", z.grad.item())
# print("dL/dw:", w.grad.item())
# print("dL/db:", b.grad.item())


    # class SimpleModel(nn.Module):
    #     def __init__(self):
    #         super().__init__()

    #         self.weight = nn.Parameter(
    #             torch.tensor(3.0)
    #         )

    #     def forward(self, x):
    #         return x * self.weight


    # model = SimpleModel()

    # print(list(model.parameters()))

    # x = torch.tensor(2.0)

    # output = model(x)

    # print(output)

    # layer = nn.Linear(
    #     in_features=3,
    #     out_features=4
    # )

    # print(layer.weight.shape)
    # print(layer.bias.shape)

    # x = torch.randn(5, 3)

    # z = layer(x)

    # a = torch.tanh(z)

    # print(a.shape)

class TorchMLP(nn.Module):
    def __init__(self, layer_sizes):
        super().__init__()

        self.layers = nn.ModuleList()

        for i in range(len(layer_sizes) - 1):
            self.layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
            x = torch.tanh(x)

        return x


def train_torch(
    model,
    optimizer,
    criterion,
    X,
    Y,
    epochs
):
    loss_history = []

    model.train()

    for epoch in range(epochs):
        optimizer.zero_grad()
        outputs = model(X)
        loss = criterion(outputs, Y)
        loss.backward()
        optimizer.step()
        loss_history.append(loss.item())

    return loss_history


def benchmark_matmul(device, size, repeats=20):
    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)

    for _ in range(5):
        c = a @ b

    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    for _ in range(repeats):
        c = a @ b

    if device.type == "cuda":
        torch.cuda.synchronize()

    end = time.perf_counter()

    return (end - start) / repeats

# numpy_model = MLP([3, 4, 2])
# torch_model = TorchMLP([3, 4, 2]).double()

# for layer in numpy_model.layers:
#     layer.weights = layer.weights.astype(np.float64)
#     layer.biases = layer.biases.astype(np.float64)

# with torch.no_grad():
#     for np_layer, pt_layer in zip(
#         numpy_model.layers,
#         torch_model.layers
#     ):
#         pt_layer.weight.copy_(
#             torch.from_numpy(np_layer.weights)
#         )

#         pt_layer.bias.copy_(
#             torch.from_numpy(np_layer.biases)
#         )

# X = np.array([
#     [2, 3, 1],
#     [1, 0, 2],
#     [-1, 2, 3],
#     [0, 1, -1]
# ], dtype=np.float64)

# Y = np.array([
#     [1, -1],
#     [-1, 1],
#     [1, 1],
#     [-1, -1]
# ], dtype=np.float64)

# X_torch = torch.from_numpy(X)
# Y_torch = torch.from_numpy(Y)

# np_predictions = numpy_model.forward(X)

# pt_predictions = torch_model(X_torch)

# print(np.allclose(
#     np_predictions,
#     pt_predictions.detach().numpy()
# ))

# np_loss = mse_loss(np_predictions, Y)

# criterion = nn.MSELoss()

# pt_loss = criterion(
#     pt_predictions,
#     Y_torch
# )

# print(np_loss)
# print(pt_loss.item())

# doutput = mse_gradient(np_predictions, Y)

# numpy_model.backward(doutput)

# pt_loss.backward()

# print("NumPy weights gradients:")
# for layer in numpy_model.layers:
#     print(layer.dweights)

# print("PyTorch weights gradients:")
# for layer in torch_model.layers:
#     print(layer.weight.grad)

# print("NumPy biases gradients:")
# for layer in numpy_model.layers:
#     print(layer.dbiases)

# print("PyTorch biases gradients:")
# for layer in torch_model.layers:
#     print(layer.bias.grad)

# optimizer = torch.optim.Adam(
#     torch_model.parameters(),
#     lr=0.001,
#     betas=(0.9, 0.999),
#     eps=1e-8
# )


# optimizer.step()

# parameter = next(torch_model.parameters())

# state = optimizer.state[parameter]

# print(state.keys())


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    X_xor = torch.tensor([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ], dtype=torch.float32, device=device)

    Y_xor = torch.tensor([
        [-1],
        [1],
        [1],
        [-1]
    ], dtype=torch.float32, device=device)

    torch.manual_seed(42)

    model = TorchMLP([2, 8, 1]).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.01
    )

    model.train()
    train_torch(
        model,
        optimizer,
        criterion,
        X_xor,
        Y_xor,
        epochs=2000
    )

    model.eval()

    with torch.no_grad():
        predictions = model(X_xor)

        binary_predictions = (
            predictions > 0
        ).int()

        binary_targets = (
            Y_xor > 0
        ).int()

        accuracy = (
            binary_predictions == binary_targets
        ).float().mean().item()

    print(predictions)
    print(binary_predictions)
    print("Accuracy:", accuracy)

    print(next(model.parameters()).device)
    print(predictions.device)

    sizes = [128, 512, 1024, 2048, 4096]
    for size in sizes:
        cpu_time = benchmark_matmul(torch.device("cpu"), size)
        print(f"CPU matmul time for size {size}: {cpu_time:.6f} seconds")

        if torch.cuda.is_available():
            gpu_time = benchmark_matmul(torch.device("cuda"), size)
            print(f"GPU matmul time for size {size}: {gpu_time:.6f} seconds")

        speedup = cpu_time / gpu_time if torch.cuda.is_available() else float('nan')
        print(f"Speedup for size {size}: {speedup:.2f}x")

    Path("checkpoints").mkdir(exist_ok=True)

    torch.save(
        model.state_dict(),
        "checkpoints/xor_model.pth"
    )

    loaded_model = TorchMLP([2, 8, 1]).to(device)

    loaded_model.load_state_dict(
        torch.load(
            "checkpoints/xor_model.pth",
            map_location=device,
            weights_only=True
        )
    )

    loaded_model.eval()

    with torch.no_grad():
        print(torch.allclose(
            model(X_xor),
            loaded_model(X_xor)
        ))


if __name__ == "__main__":
    main()