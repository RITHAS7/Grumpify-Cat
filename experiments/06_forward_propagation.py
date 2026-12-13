import numpy as np

rng = np.random.default_rng(42)


def initialize_layer(n_in, n_out):
    weights = rng.standard_normal((n_out, n_in))
    weights = weights / np.sqrt(n_in)
    weights = weights.astype(np.float32)

    biases = np.zeros(n_out, dtype=np.float32)

    return weights, biases

def dense_layer(x, weights, biases):
    z = x @ weights.T + biases
    output = np.tanh(z)

    return output

W1, b1 = initialize_layer(3, 4)
W2, b2 = initialize_layer(4, 3)
W3, b3 = initialize_layer(3, 2)

x = np.array([2, 3, 1], dtype=np.float32)

a1 = dense_layer(x, W1, b1)
a2 = dense_layer(a1, W2, b2)
output = dense_layer(a2, W3, b3)

print("Input:", x)
print("Hidden layer 1:", a1)
print("Hidden layer 2:", a2)
print("Output:", output)

print("Input shape:", x.shape)
print("Hidden 1 shape:", a1.shape)
print("Hidden 2 shape:", a2.shape)
print("Output shape:", output.shape)

class Dense:
    def __init__(self, n_in, n_out):
        self.weights, self.biases = initialize_layer(
            n_in, n_out
        )

    def forward(self, x):
        z = x @ self.weights.T + self.biases
        output = np.tanh(z)
        return output
    
    def count_parameters(self):
        return self.weights.size + self.biases.size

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

X = np.array([
    [2, 3, 1],
    [1, 0, 2],
    [-1, 2, 3],
    [0, 1, -1]
], dtype=np.float32)

layer1 = Dense(3, 4)
layer2 = Dense(4, 3)
layer3 = Dense(3, 2)

a1 = layer1.forward(X)
a2 = layer2.forward(a1)
output = layer3.forward(a2)

print("Input:", X)
print("Hidden layer 1:", a1)
print("Hidden layer 2:", a2)
print("Output:", output)

print("Number of parameters in layer 1:", layer1.count_parameters())
print("Number of parameters in layer 2:", layer2.count_parameters())
print("Number of parameters in layer 3:", layer3.count_parameters())

x_first = X[0]
a1_first = dense_layer(x_first, layer1.weights, layer1.biases)
a2_first = dense_layer(a1_first, layer2.weights, layer2.biases)
output_first = dense_layer(a2_first, layer3.weights, layer3.biases)

print("First example (independent):", output_first)
print("First row (batched):", output[0])
print("Are they close?", np.allclose(output_first, output[0]))

model = MLP([3, 4, 3, 2])

output = model.forward(X)

output1 = model.forward(X)

assert np.allclose(output, output1), "Outputs should be identical"


print(output)
print("Output shape:", output.shape)
print("Total parameters:", model.count_parameters())



# Test these three architectures using the same four-example input batch.
# Architecture	Expected output shape	Parameters
# [3, 4, 3, 2]	(4, 2)	39
# [3, 8, 1]	(4, 1)	41
# [3, 16, 8, 2]	(4, 2)	218

# Use assertions rather than only printing the outputs.

# Also verify that calling model.forward(X) twice on the same model produces identical predictions, since no parameters are being updated.
model2 = MLP([3, 4, 3, 2])
output2 = model2.forward(X)
assert output2.shape == (4, 2), "Expected output shape is (4, 2)"

model3 = MLP([3, 8, 1])
output3 = model3.forward(X)
assert output3.shape == (4, 1), "Expected output shape is (4, 1)"
assert model3.count_parameters() == 41, "Expected parameters is 41"

model4 = MLP([3, 16, 8, 2])
output4 = model4.forward(X)
assert output4.shape == (4, 2), "Expected output shape is (4, 2)"
assert model4.count_parameters() == 218, "Expected parameters is 218"