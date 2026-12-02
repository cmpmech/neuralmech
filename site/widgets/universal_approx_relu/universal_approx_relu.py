import numpy as np

from helpers import plot, relu, show_plot

# -------------------------------------- settings -------------------------------------
# model settings
NEURONS = 5  # hidden neurons, one kink each

# target
X_RANGE = 1.0  # inputs in [-X_RANGE, X_RANGE]


def target(x):
    return np.sin(np.pi * x)


# --------------------------------- handpicked weights --------------------------------
# hidden layer: neuron i is relu(x - kink_i)
kinks = np.linspace(-X_RANGE, X_RANGE, NEURONS + 1)[:-1]
W1 = np.ones(NEURONS)
b1 = -kinks

# output layer: each neuron changes the slope to that of the next segment
knots = np.append(kinks, X_RANGE)
slopes = np.diff(target(knots)) / np.diff(knots)
W2 = np.diff(slopes, prepend=0)
b2 = target(-X_RANGE)

# ---------------------------------- model prediction ---------------------------------
x = np.linspace(-X_RANGE, X_RANGE, 400)
a1 = relu(np.outer(x, W1) + b1)
y_pred = a1 @ W2 + b2
print(f"max error: {np.abs(y_pred - target(x)).max():.2e}")

# ----------------------------------- postprocessing ----------------------------------
for i in range(NEURONS):
    plot(x, W2[i] * a1[:, i], "part", panel=0, title="weighted hidden neurons")
plot(x, target(x), "target", panel=1, title="output")
plot(x, y_pred, "model", panel=1)
plot(knots, target(knots), "kink", panel=1)
show_plot()
