# -*- coding:utf-8 -*-
"""
Client Module
Executes local training with the specified training strategy
"""
import copy

import torch
import torch.nn as nn


class Client:
    def __init__(self, client_id, model, data_loader, data_size, device, train_strategy):
        self.client_id = client_id
        self.data_loader = data_loader
        self.data_size = data_size
        self.device = device
        self.train_strategy = train_strategy
        self._model_template = copy.deepcopy(model)

    def train(self, global_model, args):
        model = copy.deepcopy(global_model).to(self.device)
        model.train()

        optimizer = self._get_optimizer(model, args)
        loss_fn = self._get_loss_fn(args)
        best_model = None
        min_loss = float('inf')

        for epoch in range(args.E):
            epoch_loss = []
            for data, target in self.data_loader:
                data, target = data.to(self.device), target.to(self.device)

                optimizer.zero_grad()
                output = model(data)

                loss = self.train_strategy.compute_loss(
                    loss_fn, output, target, model, global_model
                )
                epoch_loss.append(loss.item())

                loss.backward()
                optimizer.step()

            avg_loss = sum(epoch_loss) / len(epoch_loss)
            print(f'  Client {self.client_id} Epoch {epoch + 1}/{args.E} Loss: {avg_loss:.6f}')

            if avg_loss < min_loss:
                min_loss = avg_loss
                best_model = copy.deepcopy(model)

        return best_model if best_model else model, self.data_size

    def test(self, model, args):
        model.eval()
        loss_fn = self._get_loss_fn(args)
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        with torch.no_grad():
            for data, target in self.data_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = model(data)

                if args.task_type == 'classification':
                    loss = loss_fn(output, target)
                    pred = output.argmax(dim=1)
                    total_correct += pred.eq(target).sum().item()
                else:
                    loss = loss_fn(output, target)

                total_loss += loss.item() * len(data)
                total_samples += len(data)

        avg_loss = total_loss / total_samples
        result = {'loss': avg_loss, 'samples': total_samples}

        if args.task_type == 'classification':
            result['accuracy'] = total_correct / total_samples

        return result

    def _get_optimizer(self, model, args):
        if args.optimizer == 'adam':
            return torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        elif args.optimizer == 'sgd':
            return torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
        return torch.optim.Adam(model.parameters(), lr=args.lr)

    def _get_loss_fn(self, args):
        if args.task_type == 'classification':
            return nn.CrossEntropyLoss().to(self.device)
        else:
            return nn.MSELoss().to(self.device)
