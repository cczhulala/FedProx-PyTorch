# -*- coding:utf-8 -*-
"""
Configuration Module
Loads algorithm configurations from YAML files
"""
import argparse
import os

try:
    import yaml
except ImportError:
    yaml = None


def load_yaml(path):
    if yaml is None:
        raise ImportError("PyYAML is required. Install with: pip install pyyaml")
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def load_config(config_path=None, override_args=None):
    if config_path is None:
        return _default_config()

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    config = load_yaml(config_path)

    if override_args is not None:
        config = _merge_with_args(config, override_args)

    return ArgsConfig(config)


def _default_config():
    return ArgsConfig({
        'algorithm': 'fedavg',
        'dataset': 'mnist',
        'model': 'mlp',
        'num_classes': 10,
        'input_dim': 784,
        'hidden_dim': 256,
        'K': 5,
        'C': 0.5,
        'r': 10,
        'E': 1,
        'B': 32,
        'lr': 0.01,
        'weight_decay': 1e-4,
        'optimizer': 'adam',
        'num_workers': 0,
        'eval_interval': 5,
        'task_type': 'classification',
        'seed': 42,
        'device': 'auto',
        'data_dir': './data',
        'save_model': False,
        'model_path': './models',
        'train_strategy': {'type': 'basic'},
        'agg_strategy': {'type': 'weighted_avg', 'weighted_by': 'data_size'},
    })


def _merge_with_args(config, args):
    if hasattr(args, 'algorithm') and args.algorithm:
        config['algorithm'] = args.algorithm
    if hasattr(args, 'K') and args.K:
        config['K'] = args.K
    if hasattr(args, 'r') and args.r:
        config['r'] = args.r
    if hasattr(args, 'E') and args.E:
        config['E'] = args.E
    if hasattr(args, 'lr') and args.lr:
        config['lr'] = args.lr
    if hasattr(args, 'mu') and args.mu is not None:
        config['train_strategy']['mu'] = args.mu
    if hasattr(args, 'dataset') and args.dataset:
        config['dataset'] = args.dataset
    if hasattr(args, 'model') and args.model:
        config['model'] = args.model
    if hasattr(args, 'num_classes') and args.num_classes:
        config['num_classes'] = args.num_classes
    if hasattr(args, 'save_model') and args.save_model:
        config['save_model'] = args.save_model
    return config


class ArgsConfig:
    def __init__(self, data):
        self._data = data
        for k, v in data.items():
            setattr(self, k, v)

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        return None

    def __repr__(self):
        return f"ArgsConfig({self._data})"

    def to_dict(self):
        return self._data.copy()
