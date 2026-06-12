# -*- coding:utf-8 -*-
"""
Basic Training Strategy - FedAvg
Standard training without any proximal term or modifications
"""
from ..base import TrainStrategy


class BasicTrainStrategy(TrainStrategy):
    name = "basic"

    def compute_loss(self, loss_fn, output, target, model, global_model):
        return loss_fn(output, target)
