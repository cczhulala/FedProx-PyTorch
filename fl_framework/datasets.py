# -*- coding:utf-8 -*-
"""
Dataset Management Module
Supports multiple public datasets and custom data loading
"""
import os
import sys
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import datasets, transforms

DATASET_REGISTRY = {}


def register_dataset(name):
    def decorator(cls):
        DATASET_REGISTRY[name] = cls
        return cls
    return decorator


class BaseDataset(Dataset, ABC):
    def __init__(self, args, client_id=None):
        self.args = args
        self.client_id = client_id
        self.data = None
        self.targets = None

    @abstractmethod
    def load_data(self):
        pass

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]


@register_dataset('mnist')
class MNISTDataset(BaseDataset):
    def __init__(self, args, client_id=None, train=True):
        super().__init__(args, client_id)
        self.train = train
        self.load_data()

    def load_data(self):
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        
        dataset = datasets.MNIST(
            root=self.args.data_dir,
            train=self.train,
            download=True,
            transform=transform
        )
        
        self.data = dataset.data
        self.targets = dataset.targets

    def __getitem__(self, idx):
        return self.data[idx].unsqueeze(0).float() / 255.0, self.targets[idx]


@register_dataset('cifar10')
class CIFAR10Dataset(BaseDataset):
    def __init__(self, args, client_id=None, train=True):
        super().__init__(args, client_id)
        self.train = train
        self.load_data()

    def load_data(self):
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        
        dataset = datasets.CIFAR10(
            root=self.args.data_dir,
            train=self.train,
            download=True,
            transform=transform
        )
        
        self.data = torch.tensor(dataset.data).permute(0, 3, 1, 2)
        self.targets = torch.tensor(dataset.targets)


@register_dataset('femnist')
class FEMNISTDataset(BaseDataset):
    def __init__(self, args, client_id=None, train=True):
        super().__init__(args, client_id)
        self.train = train
        self.load_data()

    def load_data(self):
        from flwr_datasets import FederatedDataset
        
        fds = FederatedDataset(dataset="femnist", partitioners={"train": 100})
        
        if self.train:
            partition = fds.load_partition(self.client_id if self.client_id else 0)
        else:
            partition = fds.load_partition(0, "test")
        
        partition.set_format("torch")
        self.data = partition["pixels"].view(-1, 1, 28, 28)
        self.targets = partition["label"]


@register_dataset('custom')
class CustomDataset(BaseDataset):
    def __init__(self, args, client_id=None, train=True):
        super().__init__(args, client_id)
        self.train = train
        self.load_data()

    def load_data(self):
        if self.client_id is not None and hasattr(self.args, 'clients'):
            client_name = self.args.clients[self.client_id]
            filename = f'{client_name}.csv'
        else:
            filename = 'data.csv'
        
        filepath = os.path.join(self.args.data_dir, filename)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Custom data file not found: {filepath}")
        
        df = pd.read_csv(filepath)
        self.data = torch.tensor(df.iloc[:, :-1].values, dtype=torch.float32)
        self.targets = torch.tensor(df.iloc[:, -1].values, dtype=torch.float32)


def get_dataset(args, dataset_name=None, client_id=None, train=True):
    dataset_name = dataset_name or args.dataset
    if dataset_name not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    return DATASET_REGISTRY[dataset_name](args, client_id, train)


def get_data_loader(args, dataset_name=None, client_id=None, train=True, batch_size=None):
    dataset = get_dataset(args, dataset_name, client_id, train)
    batch_size = batch_size or args.B
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True if train else False,
        num_workers=args.num_workers if hasattr(args, 'num_workers') else 0
    )


def split_dataset_for_clients(dataset, num_clients, args):
    total_size = len(dataset)
    sizes = [total_size // num_clients] * num_clients
    sizes[-1] += total_size % num_clients
    
    return random_split(dataset, sizes, generator=torch.Generator().manual_seed(args.seed))


def partition_data(args):
    return partition_data_for_clients(args)


def partition_data_for_clients(args):
    """
    Create partitioned data loaders for each federated client.

    Args:
        args: configuration object containing dataset, K, B, num_workers, seed

    Returns:
        list of dicts, each with keys 'train', 'test', 'data_size'
    """
    dataset_name = getattr(args, 'dataset', 'mnist')
    num_clients = getattr(args, 'K', 5)
    batch_size = getattr(args, 'B', 32)
    num_workers = getattr(args, 'num_workers', 0)
    seed = getattr(args, 'seed', 42)

    train_dataset = get_dataset(args, dataset_name, train=True)
    test_dataset = get_dataset(args, dataset_name, train=False)

    train_partitions = _split_evenly(train_dataset, num_clients, seed)
    test_partitions = _split_evenly(test_dataset, num_clients, seed)

    client_data = []
    for i in range(num_clients):
        train_loader = DataLoader(
            train_partitions[i],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers
        )
        test_loader = DataLoader(
            test_partitions[i],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers
        )
        client_data.append({
            'train': train_loader,
            'test': test_loader,
            'data_size': len(train_partitions[i])
        })

    return client_data


def _split_evenly(dataset, num_clients, seed=42):
    total_size = len(dataset)
    sizes = [total_size // num_clients] * num_clients
    sizes[-1] += total_size % num_clients
    return random_split(
        dataset, sizes,
        generator=torch.Generator().manual_seed(seed)
    )