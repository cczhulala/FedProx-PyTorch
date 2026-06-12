# -*- coding:utf-8 -*-
"""
Weighted Average Aggregation Strategy
Aggregates client models weighted by data size (standard FedAvg/FedProx aggregation)
"""
import copy

import torch

from ..base import AggStrategy


class WeightedAvgAggStrategy(AggStrategy):
    name = "weighted_avg"

    def __init__(self, config=None):
        super().__init__(config)
        self.weighted_by = self.config.get('weighted_by', 'data_size')

    def aggregate(self, global_model, client_models, client_sizes, device):
        total = sum(client_sizes)
        if total == 0:
            return global_model

        aggregated = copy.deepcopy(global_model)

        for param_key, _ in aggregated.named_parameters():
            aggregated_param = torch.zeros_like(
                dict(aggregated.named_parameters())[param_key],
                device=device
            )
            for i, client_model in enumerate(client_models):
                weight = client_sizes[i] / total
                client_param = dict(client_model.named_parameters())[param_key]
                aggregated_param = aggregated_param + weight * client_param.data

            dict(aggregated.named_parameters())[param_key].data = aggregated_param.data.clone()

        return aggregated
