from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv2d_basic(image, kernel, bias=0.0):
    height, width = image.shape
    kh, kw = kernel.shape

    image_float = image.astype(np.float32)
    kernel_float = kernel.astype(np.float32)
    bias_float = float(bias)

    out_height = height - kh + 1
    out_width = width - kw + 1

    output = np.zeros((out_height, out_width)).astype(np.float32)

    for row,col in np.ndindex(output.shape):
        input_region = image_float[row:row + kh, col:col + kw]

        output[row, col] = np.sum(input_region * kernel_float) + bias_float

    return output


def conv2d_single(
    image,
    kernel,
    bias=0.0,
    stride=1,
    padding=0
):
    image = image.astype(np.float32)
    kernel = kernel.astype(np.float32)
    bias = float(bias)

    if padding > 0:
        image = np.pad(image, pad_width=padding, mode="constant", constant_values=0)

    height, width = image.shape
    kh, kw = kernel.shape
    out_height = (height - kh) // stride + 1
    out_width = (width - kw) // stride + 1
    if out_height <= 0 or out_width <= 0:
        raise ValueError("kernel must fit within the padded image")

    output = np.zeros((out_height, out_width), dtype=np.float32)

    for row, col in np.ndindex(output.shape):
        start_y = row * stride
        start_x = col * stride

        input_region = image[start_y:start_y + kh, start_x:start_x + kw]
        output[row, col] = np.sum(input_region * kernel) + bias

    return output


def verify_output_shapes():
    cases = (
        ((5, 5), (3, 3), 0, 1, (3, 3)),
        ((5, 5), (3, 3), 1, 1, (5, 5)),
        ((5, 5), (3, 3), 1, 2, (3, 3)),
        ((8, 8), (3, 3), 1, 2, (4, 4)),
        ((8, 8), (4, 4), 1, 2, (4, 4)),
        ((8, 8), (7, 7), 3, 1, (8, 8)),
    )

    for image_shape, kernel_shape, padding, stride, expected_shape in cases:
        image = np.zeros(image_shape, dtype=np.float32)
        kernel = np.ones(kernel_shape, dtype=np.float32)
        output = conv2d_single(image, kernel, stride=stride, padding=padding)
        assert output.shape == expected_shape, (
            f"{image_shape} with {kernel_shape}, padding={padding}, "
            f"stride={stride}: expected {expected_shape}, got {output.shape}"
        )


def conv2d_numpy(
    X,
    weights,
    biases,
    stride=1,
    padding=0
):
    if stride <= 0:
        raise ValueError("stride must be greater than zero")
    if padding < 0:
        raise ValueError("padding must be non-negative")

    N, C_in, H, W = X.shape

    C_out, kernel_channels, KH, KW = weights.shape

    if C_in != kernel_channels:
        raise ValueError(f"Input channels ({C_in}) do not match kernel channels ({kernel_channels})")

    if padding > 0:
        X = np.pad(
            X,
            pad_width=((0, 0), (0, 0), (padding, padding), (padding, padding)),
            mode="constant",
            constant_values=0
        )

    H_out = (H + 2 * padding - KH) // stride + 1
    W_out = (W + 2 * padding - KW) // stride + 1
    if H_out <= 0 or W_out <= 0:
        raise ValueError("kernel must fit within the padded input")

    output = np.zeros((N, C_out, H_out, W_out), dtype=np.float32)

    for n, o, row, col in np.ndindex(output.shape):
        start_h = row * stride
        start_w = col * stride

        input_region = X[n, :, start_h:start_h + KH, start_w:start_w + KW]

        output[n, o, row, col] = np.sum(input_region * weights[o]) + biases[o]

    return output


def verify_batch_channel_output_shapes():
    cases = (
        ((1, 1, 5, 5), (1, 1, 3, 3), 1, 0, (1, 1, 3, 3)),
        ((2, 3, 8, 8), (4, 3, 3, 3), 2, 1, (2, 4, 4, 4)),
        ((1, 3, 16, 16), (8, 3, 3, 3), 1, 1, (1, 8, 16, 16)),
        ((1, 8, 16, 16), (16, 8, 4, 4), 2, 1, (1, 16, 8, 8)),
        ((1, 3, 12, 16), (4, 3, 3, 5), 1, 0, (1, 4, 10, 12)),
        ((2, 4, 8, 8), (2, 4, 1, 1), 1, 0, (2, 2, 8, 8)),
    )

    for input_shape, weight_shape, stride, padding, expected_shape in cases:
        X = np.zeros(input_shape, dtype=np.float32)
        weights = np.ones(weight_shape, dtype=np.float32)
        biases = np.zeros(weight_shape[0], dtype=np.float32)
        output = conv2d_numpy(X, weights, biases, stride=stride, padding=padding)
        assert output.shape == expected_shape, (
            f"{input_shape} with {weight_shape}, stride={stride}, "
            f"padding={padding}: expected {expected_shape}, got {output.shape}"
        )


class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))

        return x


def verify_single_channel_cases():
    image = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
    ], dtype=np.float32)
    kernel = np.array([
        [1, 2],
        [3, 4],
    ], dtype=np.float32)
    expected = np.array([
        [37, 47],
        [67, 77],
    ], dtype=np.float32)

    np.testing.assert_array_equal(conv2d_basic(image, kernel), expected)
    np.testing.assert_array_equal(conv2d_basic(image, kernel, bias=2), expected + 2)
    print("Basic cross-correlation and bias: passed (manual values)")

    identity_image = np.arange(1, 21, dtype=np.float32).reshape(4, 5)
    identity_kernel = np.array([
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 0],
    ], dtype=np.float32)
    identity_output = conv2d_single(identity_image, identity_kernel, padding=1)
    np.testing.assert_array_equal(identity_output, identity_image)
    print("Identity kernel with padding: passed")

    rng = np.random.default_rng(12)
    cases = (
        ((3, 4), (2, 3), 1, 0),
        ((4, 5), (2, 3), 2, 1),
    )
    max_error = 0.0
    for image_shape, kernel_shape, stride, padding in cases:
        image = rng.standard_normal(image_shape).astype(np.float32)
        kernel = rng.standard_normal(kernel_shape).astype(np.float32)
        bias = 0.25
        numpy_output = conv2d_single(
            image,
            kernel,
            bias=bias,
            stride=stride,
            padding=padding,
        )
        torch_output = F.conv2d(
            torch.from_numpy(image[None, None]),
            torch.from_numpy(kernel[None, None]),
            torch.tensor([bias], dtype=torch.float32),
            stride=stride,
            padding=padding,
        )[0, 0].numpy()
        np.testing.assert_allclose(numpy_output, torch_output, rtol=1e-5, atol=1e-6)
        error = float(np.max(np.abs(numpy_output - torch_output)))
        max_error = max(max_error, error)
        print(
            f"Single-channel {image_shape} x {kernel_shape}, "
            f"stride={stride}, padding={padding}: passed; "
            f"max abs error={error:.3g}"
        )
    return max_error


def verify_numpy_convolution_cases():
    cases = (
        ((1, 1, 5, 5), (1, 1, 3, 3), 1, 0),
        ((2, 3, 8, 8), (4, 3, 3, 3), 2, 1),
        ((1, 3, 16, 16), (8, 3, 3, 3), 1, 1),
        ((1, 8, 16, 16), (16, 8, 4, 4), 2, 1),
        ((1, 3, 12, 16), (4, 3, 3, 5), 1, 0),
        ((2, 4, 8, 8), (2, 4, 1, 1), 1, 0),
    )
    rng = np.random.default_rng(42)
    errors = []

    for input_shape, weight_shape, stride, padding in cases:
        X = rng.standard_normal(input_shape).astype(np.float64)
        weights = rng.standard_normal(weight_shape).astype(np.float64)
        biases = rng.standard_normal(weight_shape[0]).astype(np.float64)

        numpy_output = conv2d_numpy(X, weights, biases, stride=stride, padding=padding)
        torch_output = F.conv2d(
            torch.from_numpy(X),
            torch.from_numpy(weights),
            torch.from_numpy(biases),
            stride=stride,
            padding=padding,
        ).numpy()

        assert numpy_output.dtype == np.float64
        np.testing.assert_allclose(
            numpy_output,
            torch_output,
            rtol=1e-8,
            atol=1e-10,
        )
        error = float(np.max(np.abs(numpy_output - torch_output)))
        errors.append(error)
        print(
            f"NumPy/Torch {input_shape} x {weight_shape}, "
            f"stride={stride}, padding={padding}: passed; "
            f"max abs error={error:.3g}"
        )

    return errors


def save_filter_visualization(image_path, output_dir):
    with Image.open(image_path) as source:
        image = np.asarray(source.convert("L").resize((128, 128)), dtype=np.float32) / 255.0

    blur = np.ones((3, 3), dtype=np.float32) / 9
    sharpen = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0],
    ], dtype=np.float32)
    sobel_x = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1],
    ], dtype=np.float32)
    sobel_y = np.array([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1],
    ], dtype=np.float32)

    sobel_x_output = conv2d_single(image, sobel_x, padding=1)
    sobel_y_output = conv2d_single(image, sobel_y, padding=1)
    panels = (
        (image, "Original grayscale"),
        (conv2d_single(image, blur, padding=1), "Blur"),
        (conv2d_single(image, sharpen, padding=1), "Sharpen"),
        (sobel_x_output, "Sobel X"),
        (sobel_y_output, "Sobel Y"),
        (np.hypot(sobel_x_output, sobel_y_output), "Edge magnitude"),
    )

    figure, axes = plt.subplots(2, 3, figsize=(12, 8))
    for axis, (panel, title) in zip(axes.flat, panels):
        axis.imshow(panel, cmap="gray")
        axis.set_title(title)
        axis.axis("off")
    figure.tight_layout()
    figure_path = output_dir / "convolution_filters.png"
    figure.savefig(figure_path, dpi=140)
    plt.close(figure)
    return figure_path


def verify_feature_extractor(image_path, device, output_dir):
    from src.data.transforms import get_eval_transform

    transform = get_eval_transform(128)
    with Image.open(image_path) as source:
        input_tensor = transform(source.convert("RGB")).unsqueeze(0).to(device)

    model = FeatureExtractor().to(device).eval()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    assert parameter_count == 23584, f"expected 23584 parameters, got {parameter_count}"
    with torch.no_grad():
        features = model(input_tensor)

    assert tuple(input_tensor.shape) == (1, 3, 128, 128)
    assert tuple(features.shape) == (1, 64, 32, 32)
    assert features.device.type == device.type
    print(
        f"FeatureExtractor: input={tuple(input_tensor.shape)}, "
        f"output={tuple(features.shape)}, parameters={parameter_count}, "
        f"device={features.device}"
    )

    figure, axes = plt.subplots(2, 4, figsize=(12, 6))
    first_eight_maps = features[0, :8].detach().cpu().numpy()
    for channel, axis in enumerate(axes.flat):
        axis.imshow(first_eight_maps[channel], cmap="gray")
        axis.set_title(f"Feature map {channel}")
        axis.axis("off")
    figure.tight_layout()
    figure_path = output_dir / "feature_maps.png"
    figure.savefig(figure_path, dpi=140)
    plt.close(figure)
    return figure_path


def main():
    from src.data.splits import get_image_paths

    project_root = Path(__file__).resolve().parent.parent
    dataset_root = project_root / "data" / "grumpifycat"
    image_paths = get_image_paths(dataset_root / "trainA")
    if not image_paths:
        raise FileNotFoundError(f"No cat images found in {dataset_root / 'trainA'}")
    image_path = image_paths[0]

    output_dir = Path(__file__).resolve().parent / "outputs" / "lesson12"
    output_dir.mkdir(parents=True, exist_ok=True)

    verify_output_shapes()
    print("Single-channel output-shape cases: passed")
    verify_batch_channel_output_shapes()
    print("Batch/channel output-shape cases: passed")
    verify_single_channel_cases()
    errors = verify_numpy_convolution_cases()
    print(f"Maximum NumPy/Torch absolute error: {max(errors):.3g}")

    filter_figure = save_filter_visualization(image_path, output_dir)
    print(f"Saved convolution filter visualization: {filter_figure}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"CUDA available: {torch.cuda.get_device_name(device)}")
    else:
        print("CUDA unavailable; FeatureExtractor verification will run on CPU")
    feature_figure = verify_feature_extractor(image_path, device, output_dir)
    print(f"Saved feature-map visualization: {feature_figure}")


if __name__ == "__main__":
    main()