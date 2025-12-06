"""
This module contains utilities for handling datasets, including preprocessing,
normalization, and custom dataset classes for deep learning models.
"""

import os
import logging
import numpy as np
import pandas as pd
from typing import Dict
import torch
from PIL import Image
from torch.utils.data import Dataset
from omegaconf import DictConfig
from transformers import AutoImageProcessor

available_models = ["efficientnet", "vit", "resnet", "convnext"]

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


def unnormalize(x):
    """
    Reverse the normalization of a tensor.

    Args:
        x (torch.Tensor): Normalized tensor.

    Returns:
        torch.Tensor: Original tensor.
    """
    return x * (x.max() - x.min()) + x.min()


class IdentityTransform(object):
    """
    A placeholder transform that returns the input as-is.
    """
    def __call__(self, x, return_tensors="pt"):
        """
        Apply the identity transform.

        Args:
            x: Input data.
            return_tensors (str): Format of the returned tensors.

        Returns:
            dict: Dictionary containing the input data.
        """
        return {"pixel_values": x}


class TraceProcessor(object):
    """
    Processor for handling trace data and applying appropriate transformations
    based on the model architecture.
    """
    def __init__(self, arch):
        """
        Initialize the TraceProcessor.

        Args:
            arch: Model architecture configuration.
        """
        self.model_name = arch.name
        self.base_model = arch.base_model
        if self.model_name == "simple_cnn":
            self.image_processor = IdentityTransform()
        elif self.model_name == "yet_simple_cnn":
            self.image_processor = IdentityTransform()
        elif self.model_name in available_models:
            self.image_processor = AutoImageProcessor.from_pretrained(self.base_model)
        else:
            raise ValueError(f"Unsupported model architecture: {self.model_name}")

    def preprocess(self, x):
        """
        Preprocess the input data.

        Args:
            x: Input data.

        Returns:
            Processed input data.
        """
        if self.model_name not in ["simple_cnn", "yet_simple_cnn"]:
            #inputs = x.repeat(3, 1, 1)
            inputs = Image.fromarray(np.array(x.squeeze(0)*255).astype(np.uint8)).convert("RGB")
            return self.image_processor(inputs, return_tensors="pt")[
                "pixel_values"
            ].squeeze(0)
        else:
            return x


class TraceDataset(Dataset):
    """
    Custom dataset class for loading and processing trace data.
    """
    def __init__(self, hparams: DictConfig, run: str, arch_params: DictConfig):
        """
        Initialize the TraceDataset.

        Args:
            hparams (DictConfig): Hyperparameters and configuration.
            run (str): Run identifier (e.g., 'train', 'val', 'test').
            arch_params (DictConfig): Model architecture parameters.
        """
        super().__init__()
        self.run = run
        self.dataset_path = hparams.path

        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError("Dataset path not found")
        self.traces_path = os.path.join(self.dataset_path, "traces")
        self.labels_filepath = os.path.join(self.dataset_path, f"labels_{run}.csv")

        self.labels = pd.read_csv(self.labels_filepath, index_col=0)

        self.input_channels = hparams.input_channels
        self.output_channels = hparams.output_channels

        self.traces_list = os.listdir(self.traces_path)

        self.traces = {}
        for trace in self.traces_list:
            indx = int(trace.replace(".npy", "").split("_")[-1])
            if indx in self.labels.index:
                arr = np.load(os.path.join(self.traces_path, trace))
                self.traces[indx] = torch.Tensor(arr).unsqueeze(0)

        self.total_files = len(self.traces.keys())
        assert (
            self.total_files == self.labels.index.size
        ), "Number of traces does not match the number of corresponding labels."
        log.info(f"Number of files: {self.total_files}")

        self.labels[["GDD_norm", "TOD_norm"]] = self.labels.apply(normalize)

        self.trace_processor = TraceProcessor(arch_params)

    def __len__(self):
        """
        Return the total number of samples in the dataset.

        Returns:
            int: Total number of samples.
        """
        return self.total_files

    def __getitem__(self, index: int):
        """
        Get a sample from the dataset.

        Args:
            index (int): Index of the sample to retrieve.

        Returns:
            tuple: (input data, target labels) for the specified index.
        """
        inputs = self.trace_processor.preprocess(self.traces[self.labels.index[index]])
        return inputs, torch.Tensor(
            self.labels[["GDD_norm", "TOD_norm"]]
            .loc[self.labels.index[index]]
            .to_numpy()
        )


class TracePhaseDataset(Dataset):
    """
    Custom dataset class for loading and processing trace and phase data.
    """
    def __init__(self, hparams: DictConfig, run: str, arch_params: DictConfig):
        """
        Initialize the TracePhaseDataset.

        Args:
            hparams (DictConfig): Hyperparameters and configuration.
            run (str): Run identifier (e.g., 'train', 'val', 'test').
            arch_params (DictConfig): Model architecture parameters.
        """
        super().__init__()
        self.run = run
        self.dataset_path = hparams.path

        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError("Dataset path not found")
        self.traces_path = os.path.join(self.dataset_path, "traces")
        self.phases_path = os.path.join(self.dataset_path, "phases")
        split_filepath = os.path.join(self.dataset_path, "splits", f"{run}.txt")

        with open(split_filepath, 'r') as f:
            self.split = [int(line.replace("\n", "")) for line in f.readlines()]

        self.input_channels = hparams.input_channels
        self.output_channels = hparams.output_channels

        self.traces_list = os.listdir(self.traces_path)
        self.phases_list = os.listdir(self.phases_path)

        self.traces = {}
        for trace in self.traces_list:
            indx = int(trace.replace(".npy", "").split("_")[-1])
            if indx in self.split:
                arr = np.load(os.path.join(self.traces_path, trace))
                self.traces[indx] = torch.Tensor(arr).unsqueeze(0)

        self.phases = {}
        for phase in self.phases_list:
            indx = int(phase.replace(".npy", "").split("_")[-1])
            if indx in self.split:
                arr = np.load(os.path.join(self.phases_path, phase))
                self.phases[indx] = torch.Tensor(arr)


        self.total_traces = len(self.traces.keys())
        self.total_phases = len(self.phases.keys())
        assert (
            self.total_traces == self.total_phases
        ), "Number of traces does not match the number of corresponding labels."
        log.info(f"Number of files: {self.total_traces}")

        self.trace_processor = TraceProcessor(arch_params)

    def __len__(self):
        """
        Return the total number of samples in the dataset.

        Returns:
            int: Total number of samples.
        """
        return self.total_traces

    def __getitem__(self, index: int):
        """
        Get a sample from the dataset.

        Args:
            index (int): Index of the sample to retrieve.

        Returns:
            tuple: (input data, target labels) for the specified index.
        """
        inputs = self.trace_processor.preprocess(self.traces[self.split[index]])
        labels = self.phases[self.split[index]]
        return inputs, labels