"""
This module provides utilities for setting up and managing loggers for training
and evaluation, including TensorBoard and WandB loggers.
"""

import os
import logging
from typing import List
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger


log = logging.getLogger(__name__)


def get_logger(loggers_name: List[str], results_path: str):
    """
    Create and configure loggers based on the provided names.

    Args:
        loggers_name (List[str]): List of logger names (e.g., 'wandb', 'tensorboard').
        results_path (str): Path to save logging results.

    Returns:
        List: List of configured logger instances.
    """
    loggers = []
    for logger in loggers_name:
        if logger.lower() == 'wandb':
            logger = WandbLogger(save_dir=results_path, name=os.path.basename(results_path),
                                 project='deep-amplitude-swing', offline=False)
        elif logger.lower() == 'tensorboard':
            logger = TensorBoardLogger(
                save_dir=results_path, name=os.path.basename(results_path), default_hp_metric=False)
        else:
            log.error(f"Logger not implemented: {logger}")
        loggers.append(logger)
    return loggers
