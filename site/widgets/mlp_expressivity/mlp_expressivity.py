import numpy as np

from helpers import init_weights, show_image
from helpers import mish, sigmoid, sine, tanh

rng = np.random.default_rng(1)

# -------------------------------------- settings -------------------------------------
# model settings
HIDDEN_LAYERS = 4     # depth study: 1, 2, 4, 8
NEURONS = 128         # width study: 30, 128, 221, 337
ACTIVATION = sigmoid  # sigmoid, tanh, mish, sine
LAYERS = [2] + [NEURONS] * HIDDEN_LAYERS + [3]

# input grid
X_RANGE = 1.0  # inputs in [-X_RANGE, X_RANGE]^2
SAMPLES = 256  # fewer than the book's keep a browser run short

# ------------------------------------ prepare data -----------------------------------
x = np.linspace(-X_RANGE, X_RANGE, SAMPLES, dtype=np.float32)
y = np.linspace(-X_RANGE, X_RANGE, SAMPLES, dtype=np.float32)
x, y = np.meshgrid(x, y, indexing="ij")
mlp_input = np.stack([x.ravel(), y.ravel()], axis=1)

# --------------------------------- instantiate model ---------------------------------
model = [init_weights(n, m, rng) for n, m in zip(LAYERS, LAYERS[1:])]
print(f"parameters: {sum(w.size + b.size for w, b in model)}")

# ---------------------------------- model prediction ---------------------------------
z_pred = mlp_input
for k, (weight, bias) in enumerate(model):
    z_pred = z_pred @ weight + bias
    if k < HIDDEN_LAYERS:
        z_pred = ACTIVATION(z_pred)

# ----------------------------------- postprocessing ----------------------------------
show_image(z_pred.reshape(SAMPLES, SAMPLES, 3))
