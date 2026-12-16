import numpy as np

def l1_loss(original, reconstructed):
    difference = original - reconstructed

    absolute_error = np.abs(difference)

    cycle_loss = np.mean(absolute_error)

    return cycle_loss


# original = np.array([
#     [10, 20],
#     [30, 40]
# ], dtype=np.float32)

# reconstructed = np.array([
#     [12, 18],
#     [35, 39]
# ], dtype=np.float32)

# print("Original:\n", original)
# print("Reconstructed:\n", reconstructed)
# print("Difference:\n", difference)
# print("Absolute Error:\n", absolute_error)
# print("Cycle Loss:", cycle_loss)

## calculate cycle loss for forward and backward cycle consistency
real_a = np.array([
    [10, 20],
    [30, 40]
])

reconstructed_a = np.array([
    [12, 18],
    [35, 39]
])

real_b = np.array([
    [50, 60],
    [70, 80]
])

reconstructed_b = np.array([
    [48, 63],
    [72, 76]
])

la = l1_loss(real_a, reconstructed_a)
lb = l1_loss(real_b, reconstructed_b)

L_Total = la + lb

print("Cycle Loss for A:", la)
print("Cycle Loss for B:", lb)
print("Total Cycle Loss:", L_Total)