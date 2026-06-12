# -*- coding:utf-8 -*-# -*- coding:utf-8 -*-
"""
FedAvg Implementation
Federated Averaging: https://arxiv.org/abs/# -*- coding:utf-8 -*-
"""
FedAvg Implementation
Federated Averaging: https://arxiv.org/abs/1602.05629# -*- coding:utf-8 -*-
"""
FedAvg Implementation
Federated Averaging: https://arxiv.org/abs/1602.05629
"""
from base import BaseFed


class FedAvg(BaseFed):
    def __init__(self, args, model_class, model_args=None):
        super().__init__(args, model_class, model_args)

    def client_update(self, selected_clients, train_fn):
        for k in selected_clients:
            self.client_models[k] = train_fn(self