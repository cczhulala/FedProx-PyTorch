# -*- coding:utf-8 -*-
"""
Strategy Base Classes
Defines the interfaces for training and aggregation strategies
"""
from abc import ABC, abstractmethod


class TrainStrategy(ABC):
    """
    Interface for training strategies.
    Subclasses define how loss is computed during local training.
    """

    name = "base"

    def __init__(self, config=None):
        self.config = config or {}

    @abstractmethod
    def compute_loss(self, loss_fn, output, target, model, global_model):
        """Compute loss for local training.

        Args:
            loss_fn: loss function
            output: model output
            target: target labels
            model: current local model
            global_model: global model from server

        Returns:
            loss tensor
        """
        pass


class AggStrategy(ABC):
    """
    Interface for aggregation strategies.
    Subclasses define how client models are aggregated on the server.
    """

    name = "base"

    def __init__(self, config=None):
        self.config = config or {}

    @abstractmethod
    def aggregate(self, global_model, client_models, client_sizes, device):
        """Aggregate client models into new global model.

        Args:
            global_model: current global model
            client_models: list of trained client models
            client_sizes: list of data sizes for weighting
            device: device to use

        Returns:
            aggregated model
        """
        pass
