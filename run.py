# -*- coding:utf-8 -*-
"""
Main entry point for the Federated Learning framework.

Usage:
    python run.py --algorithm fedavg
    python run.py --config fl_framework/configs/fedprox.yaml
    python run.py --algorithm fedavg --dataset mnist --r 5 --mu 0.01
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fl_framework.core import FederatedRunner, load_config


def parse_args():
    parser = argparse.ArgumentParser(description='Federated Learning Framework')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to YAML config file')
    parser.add_argument('--algorithm', type=str, default=None,
                        choices=['fedavg', 'fedprox'],
                        help='Algorithm choice (overrides config)')
    parser.add_argument('--dataset', type=str, default=None,
                        help='Dataset choice (overrides config)')
    parser.add_argument('--model', type=str, default=None,
                        help='Model architecture (overrides config)')
    parser.add_argument('--K', type=int, default=None,
                        help='Number of clients (overrides config)')
    parser.add_argument('--C', type=float, default=None,
                        help='Client sampling rate (overrides config)')
    parser.add_argument('--r', type=int, default=None,
                        help='Number of communication rounds (overrides config)')
    parser.add_argument('--E', type=int, default=None,
                        help='Number of local epochs (overrides config)')
    parser.add_argument('--B', type=int, default=None,
                        help='Local batch size (overrides config)')
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate (overrides config)')
    parser.add_argument('--mu', type=float, default=None,
                        help='Proximal term constant for FedProx (overrides config)')
    parser.add_argument('--optimizer', type=str, default=None,
                        help='Optimizer (overrides config)')
    parser.add_argument('--task_type', type=str, default=None,
                        choices=['classification', 'regression'],
                        help='Task type (overrides config)')
    parser.add_argument('--num_workers', type=int, default=None,
                        help='Number of data loading workers (overrides config)')
    parser.add_argument('--eval_interval', type=int, default=None,
                        help='Evaluation interval in rounds (overrides config)')
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Directory where datasets are stored (overrides config)')
    parser.add_argument('--model_path', type=str, default=None,
                        help='Directory to save model (overrides config)')
    parser.add_argument('--save_model', action='store_true', default=None,
                        help='Save the trained model')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed (overrides config)')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use for training (overrides config)')
    parser.add_argument('--list', action='store_true',
                        help='List available algorithms and datasets')
    return parser.parse_args()


def _apply_overrides(args, config):
    """Apply command line overrides to config."""
    overrides = {
        'algorithm': args.algorithm,
        'dataset': args.dataset,
        'model': args.model,
        'K': args.K,
        'C': args.C,
        'r': args.r,
        'E': args.E,
        'B': args.B,
        'lr': args.lr,
        'optimizer': args.optimizer,
        'task_type': args.task_type,
        'num_workers': args.num_workers,
        'eval_interval': args.eval_interval,
        'data_dir': args.data_dir,
        'model_path': args.model_path,
        'save_model': args.save_model,
        'seed': args.seed,
        'device': args.device,
    }
    data = dict(config._data) if hasattr(config, '_data') else {}

    for k, v in overrides.items():
        if v is not None:
            data[k] = v

    if args.mu is not None:
        if 'train_strategy' not in data or not isinstance(data['train_strategy'], dict):
            data['train_strategy'] = {'type': 'proximal'}
        data['train_strategy']['mu'] = args.mu
        data['algorithm'] = 'fedprox'

    if args.algorithm and args.algorithm == 'fedprox' and args.mu is None:
        if 'train_strategy' not in data or not isinstance(data['train_strategy'], dict):
            data['train_strategy'] = {'type': 'proximal', 'mu': 0.01}

    if args.algorithm and args.algorithm == 'fedavg':
        data['train_strategy'] = {'type': 'basic'}

    from fl_framework.core.config import ArgsConfig
    return ArgsConfig(data)


def _auto_pick_config(args):
    """Automatically pick a config path based on algorithm choice."""
    if args.config:
        return args.config

    if args.algorithm:
        candidate = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            'fl_framework/configs', f'{args.algorithm}.yaml'
        )
        if os.path.exists(candidate):
            return candidate
    return None


def main():
    args = parse_args()

    if args.list:
        print('Available algorithms: fedavg, fedprox')
        print('Available datasets: mnist, cifar10, custom')
        return

    config_path = _auto_pick_config(args)
    config = load_config(config_path)
    config = _apply_overrides(args, config)

    print('=' * 60)
    print(f'Algorithm: {config.algorithm}')
    print(f'Dataset: {config.dataset}')
    print(f'Model: {config.model}')
    print(f'Rounds: {config.r} | Clients: {config.K} | Sampling: {config.C}')
    print(f'Local Epochs: {config.E} | Batch Size: {config.B} | LR: {config.lr}')
    if hasattr(config, 'train_strategy') and config.train_strategy:
        ts = config.train_strategy
        if ts.get('mu') is not None:
            print(f'Mu (Proximal): {ts.get("mu")}')
    print('=' * 60)

    runner = FederatedRunner(config)
    results = runner.run()

    if results is not None:
        print(f'\nFinal results: {results}')


if __name__ == '__main__':
    main()
