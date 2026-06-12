# -*- coding:utf-8 -*-
"""
Base Federated Learning Framework
"""
import copy
import random

import numpy as np
import torch
from tqdm import tqdm


class BaseFed:
    def __init__(self, args, model_class, model_args=None):
        self.args = args
        self.model_class = model_class
        self.model_args = model_args if model_args else {}
        
        self.global_model = model_class(**self.model_args).to(args.device)
        self.client_models = []
        for i in range(self.args.K):
            temp = copy.deepcopy(self.global_model)
            temp.name = self.args.clients[i] if hasattr(self.args, 'clients') else f'client_{i}'
            self.client_models.append(temp)

    def server(self, train_fn, test_fn=None):
        for t in tqdm(range(self.args.r)):
            print(f'round {t + 1}/{self.args.r}:')
            m = max(int(self.args.C * self.args.K), 1)
            selected_clients = random.sample(range(self.args.K), m)
            
            self.dispatch(selected_clients)
            self.client_update(selected_clients, train_fn)
            self.aggregation(selected_clients)
            
            if test_fn and (t + 1) % 5 == 0:
                test_fn(self.args, self.global_model)

        return self.global_model

    def aggregation(self, selected_clients):
        total_data_size = sum(self.client_models[j].data_size for j in selected_clients)
        
        params = {k: torch.zeros_like(v.data) for k, v in self.client_models[0].named_parameters()}
        
        for j in selected_clients:
            weight = self.client_models[j].data_size / total_data_size
            for k, v in self.client_models[j].named_parameters():
                params[k] += v.data * weight
        
        for k, v in self.global_model.named_parameters():
            v.data = params[k].data.clone()

    def dispatch(self, selected_clients):
        for j in selected_clients:
            for old_params, new_params in zip(self.client_models[j].parameters(), self.global_model.parameters()):
                old_params.data = new_params.data.clone()

    def client_update(self, selected_clients, train_fn):
        for k in selected_clients:
            self.client_models[k] = train_fn(self.args, self.client_models[k], self.global_model)

    def global_test(self, test_fn):
        model = self.global_model
        model.eval()
        if hasattr(self.args, 'clients'):
            for client in self.args.clients:
                model.name = client
                test_fn(self.args, model)
        else:
            test_fn(self.args, model)