"""
This module defines the `Network` class, which encapsulates the model,
loss function, and optimizer for training and evaluation.
"""

import os
import logging
from omegaconf import DictConfig
import torch
import lightning.pytorch as pl

# from ..metrics.metrics import Metrics
from .arch.factory import build_model
from .loss import create_loss
from .optimizer import load_optimizer

torch.set_float32_matmul_precision("high")

log = logging.getLogger(__name__)


class Network(pl.LightningModule):
    """
    A PyTorch Lightning module that integrates the model, loss function,
    and optimizer for training and evaluation.
    """

    def __init__(self, hyperparams: DictConfig = None):
        """
        Initialize the Network module.

        Args:
            hyperparams (DictConfig): Hyperparameters for the model, loss, and optimizer.
        """
        super().__init__()
        self.save_hyperparameters(hyperparams, ignore=["metrics"])
        self.in_channels = self.hparams.dataset.input_channels
        self.out_channels = self.hparams.dataset.output_channels
        self.model = build_model(hyperparams)
        self.criterion = create_loss(
            self.hparams.model.loss, verbose=self.hparams.verbose
        )

    def configure_optimizers(self):
        """
        Configure the optimizer for training.

        Returns:
            Optimizer: Configured optimizer instance.
        """
        return load_optimizer(self.model.parameters(), self.hparams.model.optimizer)

    def shared_step(self, batch):
        """
        Perform a shared step for training or validation.

        Args:
            batch: Input batch containing data and labels.

        Returns:
            tuple: Model output and loss.
        """
        x, y = batch
        output = self.model(x)
        loss = self.criterion(output, y)
        return output, loss

    def training_step(self, batch, batch_idx):
        output, train_loss = self.shared_step(batch)
        self.log("loss/train", train_loss)
        return train_loss

    def training_step_end(self, losses):
        return torch.sum(losses)

    def validation_step(self, batch, batch_idx):
        output, val_loss = self.shared_step(batch)
        # self.raster_metrics.update(output, batch[1])
        self.log(f"loss/val", val_loss)
        return val_loss

    def validation_step_end(self, losses):
        return torch.sum(losses)

    def test_step(self, batch, batch_idx):
        output, test_loss = self.shared_step(batch)
        # self.raster_metrics.update(output, batch[1])
        self.log(f"loss/test", test_loss)
        return test_loss

    def test_step_end(self, losses):
        return torch.sum(losses)

    def unnormalize(self, x):
        return x * (self.max - self.min) + self.min

    # def on_predict_start(self) -> None:
    #     self.GDD_min = self.trainer.predict_dataloaders.dataset.labels["GDD"].min()
    #     self.GDD_max = self.trainer.predict_dataloaders.dataset.labels["GDD"].max()
    #     self.TOD_min = self.trainer.predict_dataloaders.dataset.labels["TOD"].min()
    #     self.TOD_max = self.trainer.predict_dataloaders.dataset.labels["TOD"].max()
    #     self.min = torch.tensor([self.GDD_min, self.TOD_min], device=self.device)
    #     self.max = torch.tensor([self.GDD_max, self.TOD_max], device=self.device)

    def predict_step(self, batch, batch_idx):
        x, y = batch
        output = self.model(x)
        return self.unnormalize(output), self.unnormalize(y)

    def save_model(self):
        modelpath = os.path.join(self.hparams.saved_models_path, "saved_model.pth")
        weights = self.model.state_dict()
        torch.save(weights, modelpath)
