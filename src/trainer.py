import os
import logging
from typing import OrderedDict
from omegaconf import DictConfig
import torch
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import (
    DeviceStatsMonitor,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.profilers import AdvancedProfiler, PyTorchProfiler, SimpleProfiler

from .network import Network
from .logger import get_logger


log = logging.getLogger(__name__)


def gpu_availability(ids: list, verbose: bool = True):
    num_gpus = len(ids)
    strategy = 'ddp' if num_gpus > 1 else None
    acc = "gpu" if num_gpus > 0 else "cpu"
    if verbose:
        if num_gpus == 0:
            log.info("Training running in CPU")
        else:
            log.info(f"Number of selected GPUs: {num_gpus}")
            log.info(f"Selected GPUs: {ids}")
            log.info(f"Strategy: {strategy}")
    return acc, strategy


def get_callbacks(model_dirpath: str, scheduler: str or None):
    checkpoint_callback = ModelCheckpoint(dirpath=model_dirpath,
                                          monitor='loss/val', mode='min',
                                          filename='best_val_{epoch:04d}',
                                          save_top_k=1, save_last=True)
    device_stats = DeviceStatsMonitor()
    callbacks = [checkpoint_callback, device_stats]
    if scheduler != None:
        lr_monitor = LearningRateMonitor(logging_interval='epoch')
        callbacks.append(lr_monitor)
    return callbacks


def get_profiler(profiler: str):
    if profiler.lower() == "none":
        return None
    elif profiler == "simple":
        return SimpleProfiler()
    elif profiler == "advanced":
        return AdvancedProfiler()
    elif profiler == "pytorch":
        return PyTorchProfiler()
    else:
        raise NotImplementedError("Profiler not implemented")


def get_model(cfg: DictConfig):

    mode = cfg.training_mode.lower()
    if mode == "resume_training":
        if not os.path.exists(cfg.ckpt_path):
            raise FileNotFoundError(
                "Checkpoint does not found. Unable to resume")
        log.info(f"Loading checkpoint from: {cfg.ckpt_path}")
        net = Network.load_from_checkpoint(cfg.ckpt_path, **cfg)
    elif mode == "from_pretrained":
        if not os.path.exists(cfg.pth_path):
            raise FileNotFoundError(
                "Pretrained model can not be found.")
        log.info(f"Loading pretrained model from data catalogue...")
        device = f"cuda:{cfg.gpu_ids[0]}"
        pretrained_state_dict = torch.load(
            cfg.pth_path, map_location=device)
        net = Network(cfg)
        net.model.load_state_dict(pretrained_state_dict)
    elif mode == "from_scratch":
        log.info(f"Starting training from scratch...")
        net = Network(cfg)
    else:
        raise ValueError(
            f"Training mode {cfg.training_mode} is not implemented.")

    return net


def create_trainer(cfg: DictConfig) -> Trainer:

    # Check GPU availability
    acc, strategy = gpu_availability(cfg.gpu_ids, verbose=False)
    # Loggers and callbacks
    loggers = get_logger(cfg.logger.name, cfg.results_path)
    callbacks = get_callbacks(
        cfg.saved_models_path, cfg.model.optimizer.scheduler)
    profiler = get_profiler(cfg.logger.profiler)

    # Create trainer
    precision = "16-mixed" if cfg.model.mixed_precision else 32

    return Trainer(accelerator=acc, devices=cfg.gpu_ids,
                   precision=precision, logger=loggers,
                   log_every_n_steps=cfg.logger.display_training_steps,
                   max_epochs=cfg.model.epochs,
                   default_root_dir=cfg.saved_models_path,
                   callbacks=callbacks, profiler=profiler,
                   deterministic=False)
