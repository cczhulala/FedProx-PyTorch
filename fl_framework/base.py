# -*- coding:utf-8 -*-
"""
Base Federated Learning Framework
Provides abstract base class for federated learning algorithms
"""
import copy
import random
from abc import ABC, abstractmethod

import numpy as np
import torch
from tqdm import tqdm


class BaseFed(ABC):
    def __init__(self, args, model):
        self.args = args
        self.global_model = model.to(args.device)
        self.client_models = []
        self._initialize_client_models()

    def _initialize_client_models(self):
        for i in range(self.args.K):
            temp = copy.deepcopy(self.global_model)
            temp.client_id = i
            temp.name = self.args.clients[i] if hasattr(self.args, 'clients') else f'client_{i}'
            self.client_models.append(temp)

    def server(self, train_fn, test_fn=None):
        for t in tqdm(range(self.args.r)):
            print(f'[Round {t + 1}/{self.args.r}]')
            
            m = max(int(self.args.C * self.args.K), 1)
            selected_clients = random.sample(range(self.args.K), m)
            print(f'Selected clients: {selected_clients}')
            
            self.dispatch(selected_clients)
            self.client_update(selected_clients, train_fn)
            self.aggregation(selected_clients)
            
            if test_fn and (t + 1) % self.args.eval_interval == 0:
                print('Global evaluation...')
                test_fn(self.args, self.global_model)

        return self.global_model

    @abstractmethod
    def aggregation(self, selected_clients):
        pass

    def dispatch(self, selected_clients):
        for j in selected_clients:
            for old_params, new_params in zip(
                self.client_models[j].parameters(), 
                self.global_model.parameters()
            ):
                old_params.data = new_params.data.clone()

    def client_update(self, selected_clients, train_fn):
        for k in selected_clients:
            self.client_models[k] = train_fn(
                self.args, 
                self.client_models[k], 
                self.global_model,
                client_id=k
            )

    def global_test(self, test_fn):
        print('\n=== Global Test ===')
        self.global_model.eval()
        results = {}
        if hasattr(self.args, 'clients'):
            for client_name in self.args.clients:
                self.global_model.name = client_name
                print(f'Testing on {client_name}:')
                res = test_fn(self.args, self.global_model)
                results[client_name] = res
        else:
            res = test_fn(self.args, self.global_model)
            results['global'] = res
        return results

    def save_model(self, path):
        torch.save(self.global_model.state_dict(), path)
        print(f'Model saved to {path}')

    def load_model(self, path):
        self.global_model.load_state_dict(torch.load(path))
        self._initialize_client_models()
        print(f'Model loaded from {path}')