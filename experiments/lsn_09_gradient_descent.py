import numpy as np
import matplotlib.pyplot as plt
import copy

from experiments.lsn_08_backpropagation import MLP
from experiments.lsn_07_loss_functions import (
    mse_loss,
    mse_gradient
)


class SGD:
    def __init__(self, model, learning_rate=0.01):
        self.model = model
        self.learning_rate = learning_rate

    def step(self):
        for layer in self.model.layers:
            layer.weights -= self.learning_rate * layer.dweights
            layer.biases -= self.learning_rate * layer.dbiases


class Momentum:
    def __init__(
        self,
        model,
        learning_rate=0.01,
        beta=0.9
    ):
        self.model = model
        self.learning_rate = learning_rate
        self.beta = beta

        self.velocity_weights = [np.zeros_like(layer.weights) for layer in self.model.layers]
        self.velocity_biases = [np.zeros_like(layer.biases) for layer in self.model.layers]

    def step(self):
        for i, layer in enumerate(self.model.layers):
            self.velocity_weights[i] = self.beta * self.velocity_weights[i] + (1 - self.beta) * layer.dweights

            self.velocity_biases[i] = self.beta * self.velocity_biases[i] + (1 - self.beta) * layer.dbiases

            layer.weights -= self.learning_rate * self.velocity_weights[i]

            layer.biases -= self.learning_rate * self.velocity_biases[i]


class Adam:
    def __init__(
        self,
        model,
        learning_rate=0.001,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8
    ):
        self.model = model
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

        self.t = 0

        self.m_weights = [np.zeros_like(layer.weights) for layer in self.model.layers]
        self.m_biases = [np.zeros_like(layer.biases) for layer in self.model.layers]

        self.v_weights = [np.zeros_like(layer.weights) for layer in self.model.layers]
        self.v_biases = [np.zeros_like(layer.biases) for layer in self.model.layers]

    def step(self):
        self.t += 1

        for i, layer in enumerate(self.model.layers):
            self.m_weights[i] = self.beta1 * self.m_weights[i] + (1 - self.beta1) * layer.dweights
            self.m_biases[i] = self.beta1 * self.m_biases[i] + (1 - self.beta1) * layer.dbiases

            self.v_weights[i] = self.beta2 * self.v_weights[i] + (1 - self.beta2) * (layer.dweights ** 2)
            self.v_biases[i] = self.beta2 * self.v_biases[i] + (1 - self.beta2) * (layer.dbiases ** 2)

            m_hat_weights = self.m_weights[i] / (1 - self.beta1 ** self.t)
            m_hat_biases = self.m_biases[i] / (1 - self.beta1 ** self.t)
            v_hat_weights = self.v_weights[i] / (1 - self.beta2 ** self.t)
            v_hat_biases = self.v_biases[i] / (1 - self.beta2 ** self.t)

            update_amount_weights = m_hat_weights / (np.sqrt(v_hat_weights) + self.epsilon)
            update_amount_biases = m_hat_biases / (np.sqrt(v_hat_biases) + self.epsilon)

            layer.weights -= self.learning_rate * update_amount_weights
            layer.biases -= self.learning_rate * update_amount_biases


def train(model, optimizer, X, Y, epochs):
    loss_history = []

    for epoch in range(epochs):
        output = model.forward(X)
        loss = mse_loss(output, Y)
        doutput = mse_gradient(output, Y)
        model.backward(doutput)
        optimizer.step()
        loss_history.append(loss)

    return loss_history


if __name__ == "__main__":
    model = MLP([3, 4, 2])
    optimizer = SGD(model, learning_rate=0.1)

    X = np.array([
        [2, 3, 1],
        [1, 0, 2],
        [-1, 2, 3],
        [0, 1, -1]
    ], dtype=np.float32)

    Y = np.array([
        [1, -1],
        [-1, 1],
        [1, 1],
        [-1, -1]
    ], dtype=np.float32)

    model = MLP([3, 4, 2])
    optimizer = SGD(model, learning_rate=0.1)

    print("Initial Predictions: ", model.forward(X))
    print("Initial Loss: ", mse_loss(model.forward(X), Y))

    loss_history = train(
        model, optimizer, X, Y, epochs=1000
    )

    print("Final Predictions: ", model.forward(X))
    print("Final Loss: ", mse_loss(model.forward(X), Y))

    plt.plot(loss_history)
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Neural Network Training")
    plt.grid(True)

    base_model = MLP([3, 4, 2])

    learning_rates = [0.001, 0.01, 0.1, 1.0]
    loss_histories = []
    for i in range(4):
        model = copy.deepcopy(base_model)
        optimizer = SGD(model, learning_rate=learning_rates[i])
        loss_history = train(model, optimizer, X, Y, epochs=1000)
        loss_histories.append(loss_history)

    plt.figure(figsize=(10, 6))
    for i in range(4):
        plt.plot(loss_histories[i], label=f"LR={learning_rates[i]}")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Effect of Learning Rate on Training")
    plt.legend()
    plt.grid(True)
    plt.show()

    X_xor = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ], dtype=np.float32)

    Y_xor = np.array([
        [-1],
        [1],
        [1],
        [-1]
    ], dtype=np.float32)

    base_model = MLP([2, 8, 1])

    sgd_model = copy.deepcopy(base_model)
    momentum_model = copy.deepcopy(base_model)
    adam_model = copy.deepcopy(base_model)

    sgd_optimizer = SGD(sgd_model, learning_rate=0.1)
    momentum_optimizer = Momentum(
        momentum_model, learning_rate=0.1, beta=0.9
    )
    adam_optimizer = Adam(adam_model, learning_rate=0.01)

    optimizer_runs = {
        "SGD": (sgd_model, sgd_optimizer),
        "Momentum": (momentum_model, momentum_optimizer),
        "Adam": (adam_model, adam_optimizer),
    }

    binary_targets = (Y_xor > 0).astype(int)
    expected_predictions = np.array([
        [0],
        [1],
        [1],
        [0]
    ])

    xor_results = {}
    for name, (model, optimizer) in optimizer_runs.items():
        initial_loss = mse_loss(model.forward(X_xor), Y_xor)
        loss_history = train(
            model, optimizer, X_xor, Y_xor, epochs=2000
        )
        predictions = model.forward(X_xor)
        binary_predictions = (predictions > 0).astype(int)
        final_loss = mse_loss(predictions, Y_xor)
        accuracy = np.mean(binary_predictions == binary_targets)

        xor_results[name] = {
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "accuracy": accuracy,
            "loss_history": loss_history,
            "predictions": predictions,
            "binary_predictions": binary_predictions,
        }

        print(f"{name}:")
        print("  Initial loss:", initial_loss)
        print("  Final loss:", final_loss)
        print("  Binary predictions:\n", binary_predictions)
        print("  Accuracy:", accuracy)

        assert np.array_equal(binary_predictions, expected_predictions), (
            f"{name} did not learn XOR: {binary_predictions.ravel()}"
        )

    plt.figure(figsize=(10, 6))
    for name, result in xor_results.items():
        plt.plot(result["loss_history"], label=name)
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("XOR Training: Optimizer Comparison")
    plt.legend()
    plt.grid(True)
    plt.show()