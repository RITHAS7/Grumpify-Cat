import numpy as np

x = np.array([2, 3, 1], dtype=np.float32)
# w = np.array([0.5, -1, 2], dtype=np.float32)

# b = 0.5

# weighted_sum = 0.0

# for i in range(len(x)):
#     weighted_sum += x[i] * w[i]

# z = weighted_sum + b
# y = np.tanh(z)

# print("Weighted sum:", weighted_sum)
# print("Preactivation:", z)
# print("Neuron output:", y)

# z = np.dot(w, x) + b
# y = np.tanh(z)

# print("Vectorized output:", y)

W = np.array([
    [0.5, -1, 2],
    [1, 0.5, -0.5]
], dtype=np.float32)

b = np.array([0.5, -1], dtype=np.float32)

z = W @ x + b
y = np.tanh(z)

# print("Weight shape:", W.shape)
# print("Input shape:", x.shape)
# print("Bias shape:", b.shape)

# print("Preactivations:", z)
# print("Layer output:", y)


def relu(x):
    return np.maximum(0, x)

def leaky_relu(x, alpha=0.2):
    return np.maximum(alpha * x, x)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

values = np.array([-3, -1, 0, 1, 3], dtype=np.float32)

W = np.array([
    [0.5, -1, 2, 1, 1.5],
    [1, 0.5, -0.5,-1.5, 2]
], dtype=np.float32)

b = np.array([0.5, -1], dtype=np.float32)

z = W @ values + b

print("Preactivations:", z)
print("ReLU activations:", relu(z))
print("Leaky ReLU activations:", leaky_relu(z))
print("Sigmoid activations:", sigmoid(z))

def neuron(x, weights, bias):
    z = np.dot(weights, x) + bias
    output = np.tanh(z)
    return output

def dense_layer(x, weights, biases):
    z = weights @ x + biases
    output = np.tanh(z)
    return output

def count_parameters(weights, biases):
    weight_count = weights.size
    bias_count = biases.size
    total_count = weight_count + bias_count
    return total_count


x = np.array([2, 3, 1], dtype=np.float32)

W = np.array([
    [0.5, -1, 2],
    [1, 0.5, -0.5]
], dtype=np.float32)

b = np.array([0.5, -1], dtype=np.float32)

assert np.isclose(
    neuron(x, W[0], b[0]), 0.462117
)

assert np.allclose(
    dense_layer(x, W, b),
    [0.462117, 0.964028]
)

assert count_parameters(W, b) == 8

assert np.allclose(
    relu(values), [0, 0, 0, 1, 3]
)

assert np.allclose(
    leaky_relu(values), [-0.6, -0.2, 0, 1, 3]
)

print("All tests passed!")