from torch import nn


def build_model(input_dim: int, hidden_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(0.25),
        nn.Linear(hidden_dim, 1),
    )
