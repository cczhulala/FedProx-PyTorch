# -*- coding:utf-8 -*-
"""
Strategy Registry
Auto-discovers and registers strategies from the trainStrategies and aggStrategies modules
"""
import importlib
import os
import inspect

from .base import TrainStrategy, AggStrategy

_train_registry = {}
_agg_registry = {}
_initialized = False


def _discover_strategies():
    """Discover all strategy classes in the submodules and register them."""
    global _initialized
    if _initialized:
        return
    _initialized = True

    base_dir = os.path.dirname(os.path.abspath(__file__))

    train_dir = os.path.join(base_dir, 'trainStrategies')
    if os.path.isdir(train_dir):
        _import_and_register(train_dir, 'trainStrategies', TrainStrategy, _train_registry)

    agg_dir = os.path.join(base_dir, 'aggStrategies')
    if os.path.isdir(agg_dir):
        _import_and_register(agg_dir, 'aggStrategies', AggStrategy, _agg_registry)


def _import_and_register(directory, module_name, base_class, registry):
    for filename in os.listdir(directory):
        if not filename.endswith('.py') or filename.startswith('_'):
            continue
        module_path = f'fl_framework.strategies.{module_name}.{filename[:-3]}'
        module = importlib.import_module(module_path)

        for attr_name in dir(module):
            attr = getattr(module, attr_name)
            if (inspect.isclass(attr)
                    and issubclass(attr, base_class)
                    and attr is not base_class
                    and not inspect.isabstract(attr)):
                name = getattr(attr, 'name', attr_name.lower())
                registry[name] = attr
                if name != attr_name.lower():
                    registry[attr_name.lower()] = attr


def register_train_strategy(name, strategy_class):
    """Manually register a training strategy."""
    _discover_strategies()
    _train_registry[name] = strategy_class


def register_agg_strategy(name, strategy_class):
    """Manually register an aggregation strategy."""
    _discover_strategies()
    _agg_registry[name] = strategy_class


def get_train_strategy(config):
    """Get a training strategy from configuration.

    Args:
        config: dict with 'type' key and additional parameters

    Returns:
        TrainStrategy instance
    """
    _discover_strategies()
    if config is None:
        config = {'type': 'basic'}

    strategy_type = config.get('type', 'basic')
    if strategy_type not in _train_registry:
        available = ', '.join(_train_registry.keys())
        raise ValueError(f"Unknown train strategy '{strategy_type}'. Available: {available}")

    return _train_registry[strategy_type](config)


def get_agg_strategy(config):
    """Get an aggregation strategy from configuration.

    Args:
        config: dict with 'type' key and additional parameters

    Returns:
        AggStrategy instance
    """
    _discover_strategies()
    if config is None:
        config = {'type': 'weighted_avg'}

    strategy_type = config.get('type', 'weighted_avg')
    if strategy_type not in _agg_registry:
        available = ', '.join(_agg_registry.keys())
        raise ValueError(f"Unknown aggregation strategy '{strategy_type}'. Available: {available}")

    return _agg_registry[strategy_type](config)


def list_train_strategies():
    _discover_strategies()
    return list(_train_registry.keys())


def list_agg_strategies():
    _discover_strategies()
    return list(_agg_registry.keys())
