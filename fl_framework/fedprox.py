# -*- coding:utf-8 -*-
"""
FedProx Implementation
Federated Optimization for Heterogeneous Networks: https://arxiv.org/abs/1812.06127
"""
import torch

from .base import BaseFed


class FedProx(BaseFed):
    def __init__(self, args, model):
        super().__init__(args, model)
        self.mu = args.mu if hasattr(args, 'mu') else 0.01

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

    def client_update(self, selected_clients, train_fn):
        for k in selected_clients:
            self.client_models[k] = train_fn(
                self.args, 
                self.client_models[k], 
                self.global_model,
                client_id=k,
                mu=self.mu
            )