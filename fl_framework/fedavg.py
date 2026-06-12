# -*- coding:utf-8 -*-
"""
FedAvg Implementation
Federated Averaging: https://arxiv.org/abs/1602.05629
"""
import torch

from .base import BaseFed


class FedAvg(BaseFed):
    def __init__(self, args, model):
        super().__init__(args, model)

    def aggregation(self, selected_clients):
        total_data_size = sum(self.client_models[j].data_size for j in selected_clients)
        
        params = {
            k: torch.zeros_like(v.data, device=self.args.device) 
            for k, v in self.client_models[0].named_parameters()
        }
        
        for j in selected_clients:
            weight = self.client_models[j].data_size / total_data_size
            for k, v in self.client_models[j].named_parameters():
                params[k] += v.data * weight
        
        for k, v in self.global_model.named_parameters():
            v.data = params[k].data.clone()
        
        print(f'Aggregated {len(selected_clients)} clients')