import numpy as np

from experiments.lsn_06_forward_propagation import MLP


def mse_loss(prediction, target):
    return np.mean((prediction - target) ** 2)


def mae_loss(prediction, target):
    return np.mean(np.abs(prediction - target))


def bce_loss(prediction, target):
    probabilities = np.clip(prediction, 1e-7, 1 - 1e-7)
    bce = - (target * np.log(probabilities) + (1 - target) * np.log(1 - probabilities))
    return np.mean(bce)


def mse_gradient(prediction, target):
    return 2 * (prediction - target) / prediction.size


def mae_gradient(prediction, target):
    return np.sign(prediction - target) / prediction.size


def bce_gradient(prediction, target):
    probabilities = np.clip(prediction, 1e-7, 1 - 1e-7)
    return (probabilities - target) / (probabilities * (1 - probabilities) * probabilities.size)


def numerical_gradient(loss_fn, prediction, target, index, h=1e-5):
    pred_plus = prediction.copy()
    pred_minus = prediction.copy()

    pred_plus[index] += h
    pred_minus[index] -= h

    loss_plus = loss_fn(pred_plus, target)
    loss_minus = loss_fn(pred_minus, target)

    return (loss_plus - loss_minus) / (2 * h)


if __name__ == "__main__":
    prediction = np.array([2, 5, 1], dtype=np.float64)
    target = np.array([3, 2, 1], dtype=np.float64)
    probabilities = np.array([0.9, 0.2, 0.8])
    labels = np.array([1, 0, 1])

    print("MSE Loss:", mse_loss(prediction, target))
    print("MAE Loss:", mae_loss(prediction, target))
    print("BCE Loss:", bce_loss(probabilities, labels))

    print("MSE Gradient:", mse_gradient(prediction, target))
    print("MAE Gradient:", mae_gradient(prediction, target))
    print("BCE Gradient:", bce_gradient(probabilities, labels))

    analytical = mse_gradient(prediction, target)

    for i in range(prediction.size):
        numerical = numerical_gradient(
            mse_loss, prediction, target, i
        )

        print("Analytical:", analytical[i])
        print("Numerical:", numerical)

        assert np.isclose(
            analytical[i], numerical, atol=1e-6
        )

    mae_prediction = np.array(
        [2, 5, 1.5], dtype=np.float64
    )

    analytical = mae_gradient(mae_prediction, target)

    for i in range(mae_prediction.size):
        numerical = numerical_gradient(
            mae_loss, mae_prediction, target, i
        )

        print("Analytical:", analytical[i])
        print("Numerical:", numerical)

        assert np.isclose(
            analytical[i], numerical, atol=1e-6
        )

    analytical = bce_gradient(probabilities, labels)

    for i in range(probabilities.size):
        numerical = numerical_gradient(
            bce_loss, probabilities, labels, i
        )

        print("Analytical:", analytical[i])
        print("Numerical:", numerical)

        assert np.isclose(
            analytical[i], numerical, atol=1e-6
        )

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
    output = model.forward(X)

    print("Input:", X)
    print("Output:", output)
    print("Target:", Y)
    print("MSE Loss:", mse_loss(output, Y))
    print("MAE Loss:", mae_loss(output, Y))

    grad = mse_gradient(output, Y)

    print("MSE Gradient:", grad)
    print(grad.shape)
