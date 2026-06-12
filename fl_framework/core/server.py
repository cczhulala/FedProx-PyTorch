# -*- coding:utf-8 -*-
"""
Server Module
Manages client selection and model aggregation using aggregation strategy
"""
import copy
import random


class Server:
    def __init__(self, model, agg_strategy, device):
        self.global_model = copy.deepcopy(model)
        self.agg_strategy = agg_strategy
        self.device = device

    def select_clients(self, num_total, num_select):
        k = max(int(num_select), 1)
        k = min(k, num_total)
        selected = random.sample(range(num_total), k)
        return sorted(selected)

    def aggregate(self, client_models, client_sizes):
        self.global_model = self.agg_strategy.aggregate(
            self.global_model, client_models, client_sizes, self.device
        )
        return self.global_model

    def get_global_model(self):
        return self.global_model
