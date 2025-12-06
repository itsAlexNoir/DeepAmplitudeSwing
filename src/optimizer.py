"""
This module provides utilities for creating and configuring optimizers and
learning rate schedulers for training deep learning models.
"""

import logging
from omegaconf import DictConfig
from typing import Iterator
from torch.optim import Adam, AdamW, RAdam, SGD
from torch.optim.lr_scheduler import ExponentialLR


log = logging.getLogger(__name__)


def get_optimizer(name: str):
    """
    Retrieve the optimizer class based on its name.

    Args:
        name (str): Name of the optimizer (e.g., 'adam', 'sgd').

    Returns:
        Optimizer: Optimizer class.

    Raises:
        NotImplementedError: If the optimizer is not implemented.
    """
    optimizers = {'adam': Adam, 'adamw': AdamW, 'radam': RAdam, 'sgd': SGD}
    if name.lower() not in optimizers.keys():
        raise NotImplementedError(f"Optimizer not implemented: {name}")
    return optimizers[name.lower()]

def get_scheduler(name: str):
    """
    Retrieve the learning rate scheduler class based on its name.

    Args:
        name (str): Name of the scheduler (e.g., 'exponential', 'none').

    Returns:
        Scheduler: Scheduler class or None if not specified.

    Raises:
        ValueError: If the scheduler is not implemented.
    """
    schedulers = {'exponential': ExponentialLR, 'none': None}
    if name is None:
        name = "none"
    if name.lower() in schedulers.keys():
        return schedulers[name.lower()]
    else:
        raise ValueError(f"Scheduler not implemented: {name}")    

def load_optimizer(model_params: Iterator, hparams: DictConfig):
    """
    Create and configure an optimizer and optional scheduler.

    Args:
        model_params (Iterator): Model parameters to optimize.
        hparams (DictConfig): Hyperparameters for the optimizer and scheduler.

    Returns:
        list: List containing the optimizer and optional scheduler.
    """
    optim = get_optimizer(hparams.name)
    if hparams.name == 'sgd':
        optimizer = optim(model_params, hparams.learning_rate, hparams.momentum, weight_decay=hparams.weight_decay, nesterov=hparams.nesterov)
    else:
        optimizer = optim(model_params, hparams.learning_rate, weight_decay=hparams.weight_decay)
    sched = get_scheduler(hparams.scheduler)
    if sched != None:
        scheduler = {'scheduler': sched(optimizer, hparams.exponential_decay), 'name': 'learning rate'}
        return [optimizer], [scheduler]
    else:
        return [optimizer]
