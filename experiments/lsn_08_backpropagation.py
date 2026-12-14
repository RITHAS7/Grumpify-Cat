import numpy as np
from experiments.lsn_07_loss_functions import (
    mse_loss,
    mse_gradient
)

rng = np.random.default_rng(42)


def initialize_layer(n_in, n_out):
    weights = rng.standard_normal((n_out, n_in))
    weights = weights / np.sqrt(n_in)
    weights = weights.astype(np.float32)

    biases = np.zeros(n_out, dtype=np.float32)

    return weights, biases

class Dense:
    def __init__(self, n_in, n_out):
        self.weights, self.biases = initialize_layer(
            n_in, n_out
        )
        self.dweights = np.zeros_like(self.weights)
        self.dbiases = np.zeros_like(self.biases)

    def forward(self, x):
        self.input = x

        z = x @ self.weights.T + self.biases
        self.output = np.tanh(z)

        return self.output
    
    def count_parameters(self):
        return self.weights.size + self.biases.size

    def backward(self, doutput):
        dZ = doutput * (1 - self.output ** 2)

        self.dweights = dZ.T @ self.input
        self.dbiases = np.sum(dZ, axis=0)
        self.dinput = dZ @ self.weights
        return self.dinput

class MLP:
    def __init__(self, layer_sizes):
        self.layers = []
        for i in range(len(layer_sizes) - 1):
            self.layers.append(Dense(layer_sizes[i], layer_sizes[i + 1]))

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def count_parameters(self):
        return sum(layer.count_parameters() for layer in self.layers)
    
    def backward(self, doutput):
        for layer in reversed(self.layers):
            doutput = layer.backward(doutput)
        return doutput


def numerical_parameter_gradient(
    model, X, Y, parameter, index, h=1e-5
):
    original = parameter[index]

    parameter[index] = original + h
    loss_plus = mse_loss(model.forward(X), Y)

    parameter[index] = original - h
    loss_minus = mse_loss(model.forward(X), Y)

    parameter[index] = original

    return (loss_plus - loss_minus) / (2 * h)


def main():
    x = 2.0
    w = 0.5
    b = 0.0
    target = 1.0

    z = w * x + b
    a = np.tanh(z)
    loss = mse_loss(a, target)

    da = 2 * (a - target)
    dz = da * (1 - a ** 2)
    dw = dz * x
    db = dz * 1.0
    dx = dz * w

    print("Z:", z)
    print("A:", a)
    print("Loss:", loss)
    print("dA:", da)
    print("dZ:", dz)
    print("dW:", dw)
    print("dB:", db)
    print("dX:", dx)

    layer = Dense(3, 2)

    X = np.array([
        [2, 3, 1],
        [1, 0, 2],
        [-1, 2, 3],
        [0, 1, -1]
    ], dtype=np.float32)

    output = layer.forward(X)
    doutput = np.ones_like(output)
    dinput = layer.backward(doutput)

    assert layer.dweights.shape == (2, 3)
    assert layer.dbiases.shape == (2,)
    assert dinput.shape == (4, 3)

    Y = np.array([
        [1, -1],
        [-1, 1],
        [1, 1],
        [-1, -1]
    ], dtype=np.float32)

    model = MLP([3, 4, 2])

    prediction = model.forward(X)
    loss = mse_loss(prediction, Y)
    doutput = mse_gradient(prediction, Y)
    dinput = model.backward(doutput)

    for i, layer in enumerate(model.layers):
        print(f"Layer {i + 1}:")
        print("Weights:\n", layer.weights)
        print("Biases:\n", layer.biases)
        print("Weight Gradients:\n", layer.dweights)
        print("Bias Gradients:\n", layer.dbiases)
        print()

    X = X.astype(np.float64)
    Y = Y.astype(np.float64)

    for layer in model.layers:
        layer.weights = layer.weights.astype(np.float64)
        layer.biases = layer.biases.astype(np.float64)

    prediction = model.forward(X)
    doutput = mse_gradient(prediction, Y)
    model.backward(doutput)

    total_checked = 0
    maximum_absolute_error = 0.0

    for layer in model.layers:
        for parameter, analytical_gradients in (
            (layer.weights, layer.dweights),
            (layer.biases, layer.dbiases),
        ):
            for index in np.ndindex(parameter.shape):
                analytical = analytical_gradients[index]
                numerical = numerical_parameter_gradient(
                    model,
                    X,
                    Y,
                    parameter,
                    index
                )
                absolute_error = abs(analytical - numerical)
                maximum_absolute_error = max(
                    maximum_absolute_error,
                    absolute_error
                )
                total_checked += 1

                assert np.isclose(
                    analytical,
                    numerical,
                    atol=1e-6
                ), (
                    f"Gradient mismatch at parameter {index}: "
                    f"analytical={analytical}, numerical={numerical}"
                )

    assert total_checked == model.count_parameters()

    print("Unique parameters checked:", total_checked)
    print("Maximum absolute error:", maximum_absolute_error)


if __name__ == "__main__":
    main()

