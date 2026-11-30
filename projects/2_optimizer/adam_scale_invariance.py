import torch

torch.manual_seed(0)
torch.backends.cudnn.deterministic = True
torch.set_default_dtype(torch.float64)

# -------------------------------------- settings -------------------------------------
# hyperparameters
OPTIMIZER = torch.optim.Adam  # torch.optim.SGD
LR = 0.3  # 1e-2 for SGD
EPOCHS = 100

D = 100
SCALE = 10 ** torch.empty(D).uniform_(-3, 3)
guess = torch.empty(D).uniform_(0, 4)


def f(theta):
    return (theta - 2) ** 4 + (theta - 2) ** 2


# ------------------------------------ optimization -----------------------------------
def optimize(scale):
    theta = torch.nn.Parameter(guess.clone())
    optimizer = OPTIMIZER([theta], lr=LR)
    history = [theta.detach().clone()]
    for _ in range(EPOCHS):
        optimizer.zero_grad()
        cost = (scale * f(theta)).sum()
        cost.backward()
        optimizer.step()
        history.append(theta.detach().clone())
    return torch.stack(history)


history = optimize(torch.ones(D))
history_scaled = optimize(SCALE)

# ----------------------------------- postprocessing ----------------------------------
print(f"scales {SCALE.numpy()}")
print(f"final theta {history[-1].numpy()}")
print(f"final theta scaled {history_scaled[-1].numpy()}")
print(f"max deviation {(history - history_scaled).abs().max():.2e}")
