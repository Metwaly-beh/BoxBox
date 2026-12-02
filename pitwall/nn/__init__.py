"""Person 2: Modular NumPy Neural Network Library built completely from scratch."""
from .activations import LeakyReLU, Linear, ReLU, SiLU, Sigmoid, Tanh, make_activation
from .layers import Conv1D, Dense, Dropout, LastTimestep, Layer, LayerNorm, Parameter, Sequential
from .losses import HuberLoss, Loss, MAELoss, MSELoss, make_loss
from .optimizers import (
    Adam,
    CosineAnnealingLR,
    Optimizer,
    ReduceLROnPlateau,
    SGD,
    StepLR,
    clip_grad_norm,
)
from .trainer import (
    MLPConfig,
    NumPyCNNConfig,
    NumPyMLPRegressor,
    NumPyTemporalCNNRegressor,
    fit_best_numpy_mlp,
    numpy_mlp_candidates,
)

__all__ = [
    "Parameter", "Layer", "Dense", "Conv1D", "LayerNorm", "Dropout", "LastTimestep", "Sequential",
    "Sigmoid", "Tanh", "ReLU", "LeakyReLU", "SiLU", "Linear", "make_activation",
    "Loss", "MSELoss", "MAELoss", "HuberLoss", "make_loss",
    "Optimizer", "SGD", "Adam", "StepLR", "CosineAnnealingLR", "ReduceLROnPlateau", "clip_grad_norm",
    "MLPConfig", "NumPyCNNConfig", "NumPyMLPRegressor", "NumPyTemporalCNNRegressor",
    "numpy_mlp_candidates", "fit_best_numpy_mlp",
]
