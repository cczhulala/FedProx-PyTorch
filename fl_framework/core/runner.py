# -*- coding:utf-8 -*-
"""
FederatedRunner Module
The main orchestrator that ties together server, clients, and strategies
"""
import copy
import logging
import os
import random

import numpy as np
import torch

from ..datasets import partition_data_for_clients
from ..models import get_model
from ..strategies import get_train_strategy, get_agg_strategy
from ..utils import save_results

from .client import Client
from .server import Server


class FederatedRunner:
    def __init__(self, args):
        self.args = args
        self._setup_device()
        self._setup_seed()
        self._setup_logging()

    def run(self):
        self.logger.info(f"[{self.args.algorithm}] Training on {self.args.dataset}")
        self._build_components()

        for r in range(self.args.r):
            print(f"\n=== Round {r + 1}/{self.args.r} ===")
            selected = self.server.select_clients(self.args.K, self.args.K * self.args.C)
            print(f"Selected clients: {selected}")

            client_models = []
            client_sizes = []

            for cid in selected:
                trained_model, data_size = self.clients[cid].train(
                    self.server.get_global_model(), self.args
                )
                client_models.append(trained_model)
                client_sizes.append(data_size)

            self.server.aggregate(client_models, client_sizes)

            if (r + 1) % self.args.eval_interval == 0:
                self._evaluate(r + 1)

        results = self._final_evaluate()

        if self.args.save_model:
            self._save_model()

        save_results(results)
        self.logger.info("Training completed successfully!")
        return results

    def _setup_device(self):
        device = getattr(self.args, 'device', 'auto')
        if device == 'auto' or device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.args.device = device
        self.device = device

    def _setup_seed(self):
        seed = getattr(self.args, 'seed', 42)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _setup_logging(self):
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            force=True
        )
        self.logger = logging.getLogger('fl_framework')

    def _build_components(self):
        self.logger.info("Initializing components...")
        client_data = partition_data_for_clients(self.args)

        model = get_model(self.args)
        self.logger.info(f"Model: {self.args.model}")

        train_strategy = get_train_strategy(self.args.train_strategy)
        self.logger.info(f"Train Strategy: {train_strategy.name}")

        agg_strategy = get_agg_strategy(self.args.agg_strategy)
        self.logger.info(f"Aggregation Strategy: {agg_strategy.name}")

        self.server = Server(model, agg_strategy, self.device)

        self.clients = []
        for cid in range(self.args.K):
            client = Client(
                client_id=cid,
                model=model,
                data_loader=client_data[cid]['train'],
                data_size=client_data[cid]['data_size'],
                device=self.device,
                train_strategy=train_strategy,
            )
            self.clients.append(client)

        self._test_loaders = [client_data[cid]['test'] for cid in range(self.args.K)]

    def _evaluate(self, round_num):
        model = self.server.get_global_model().to(self.device)
        model.eval()
        self.logger.info(f"Evaluating at round {round_num}...")
        result = self._run_eval(model)
        if result is not None:
            self.logger.info(f"Result: {result}")

    def _final_evaluate(self):
        print("\n=== Final Evaluation ===")
        self.logger.info("Running final evaluation...")
        model = self.server.get_global_model().to(self.device)
        model.eval()
        result = self._run_eval(model)
        return result

    def _run_eval(self, model):
        if self.args.task_type == 'classification':
            correct = 0
            total = 0
            loss_fn = torch.nn.CrossEntropyLoss().to(self.device)
            total_loss = 0.0
            with torch.no_grad():
                for loader in self._test_loaders:
                    for data, target in loader:
                        data, target = data.to(self.device), target.to(self.device)
                        output = model(data)
                        pred = output.argmax(dim=1)
                        correct += pred.eq(target).sum().item()
                        loss = loss_fn(output, target)
                        total_loss += loss.item() * len(data)
                        total += len(data)
            if total == 0:
                return None
            accuracy = correct / total
            avg_loss = total_loss / total
            print(f"Test Accuracy: {accuracy:.4f}, Loss: {avg_loss:.6f}")
            return {'accuracy': accuracy, 'loss': avg_loss, 'samples': total}
        else:
            loss_fn = torch.nn.MSELoss().to(self.device)
            total_loss = 0.0
            total = 0
            with torch.no_grad():
                for loader in self._test_loaders:
                    for data, target in loader:
                        data, target = data.to(self.device), target.to(self.device)
                        output = model(data)
                        loss = loss_fn(output, target)
                        total_loss += loss.item() * len(data)
                        total += len(data)
            if total == 0:
                return None
            avg_loss = total_loss / total
            rmse = np.sqrt(avg_loss)
            print(f"Test RMSE: {rmse:.6f}")
            return {'rmse': rmse, 'loss': avg_loss, 'samples': total}

    def _save_model(self):
        os.makedirs(self.args.model_path, exist_ok=True)
        path = os.path.join(self.args.model_path, f"{self.args.algorithm}.pth")
        torch.save(self.server.get_global_model().state_dict(), path)
        self.logger.info(f"Model saved to {path}")
