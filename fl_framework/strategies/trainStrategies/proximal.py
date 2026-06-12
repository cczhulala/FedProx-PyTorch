# -*- coding:utf-8 -*-
"""
Proximal Training Strategy - FedProx
Adds a proximal term to the loss to penalize deviations from the global model
"""
import torch

from ..base import TrainStrategy


class ProximalTrainStrategy(TrainStrategy):
    name = "proximal"

    def __init__(self, config=None):
        super().__init__(config)
        self.mu = self.config.get('mu', 0.01)

    def compute_loss(self, loss_fn, output, target, model, global_model):
        base_loss = loss_fn(output, target)

        proximal_term = torch.tensor(0.0, device=output.device)
        for w, w_t in zip(model.parameters(), global_model.parameters()):
            proximal_term += (w - w_t).norm(2)

        return base_loss + (self.mu / 2) * proximal_term
