"""
This module defines loss functions and utilities for creating and managing
custom loss functions for training deep learning models.
"""

import logging
from omegaconf import DictConfig
import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)


def normalize(x):
    """
    Normalize the input tensor to the range [0, 1].

    Args:
        x (torch.Tensor): Input tensor.

    Returns:
        torch.Tensor: Normalized tensor.
    """
    return (x - x.min()) / (x.max() - x.min())


def get_redux_op(reduction: str = "mean"):
    """
    Get the reduction operation based on the specified reduction type.

    Args:
        reduction (str): Reduction type ('mean' or 'sum').

    Returns:
        Callable: Reduction operation.

    Raises:
        NotImplementedError: If the reduction type is not supported.
    """
    if reduction == "mean":
        return torch.mean
    elif reduction == "sum":
        return torch.sum
    else:
        raise NotImplementedError("Loss reduction operation not implemented")


def create_loss(hparams: DictConfig, verbose: bool = False, **kwargs):
    """
    Create a loss function based on the provided hyperparameters.

    Args:
        hparams (DictConfig): Hyperparameters for the loss function.
        verbose (bool): Whether to print verbose output.
        **kwargs: Additional arguments for the loss function.

    Returns:
        nn.Module: Loss function instance.

    Raises:
        NotImplementedError: If the specified loss function is not implemented.
    """
    name = hparams.name.lower()
    criterions = {"mse": nn.MSELoss, "mae": nn.L1Loss}
    if name not in criterions.keys():
        raise NotImplementedError(f"Loss not implemented: {name}")

    else:
        return criterions[name](hparams.reduction, verbose, **kwargs)
