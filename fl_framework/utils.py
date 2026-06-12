# -*- coding:utf-8 -*-
"""
Utilities Module
Provides helper functions for logging, result saving, etc.
"""
import json
import logging
import os
import time


def setup_logger(log_dir='logs', log_name='fl_training.log'):
    os.makedirs(log_dir, exist_ok=True)
    
    logger = logging.getLogger('fl_framework')
    logger.setLevel(logging.INFO)
    
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    file_handler = logging.FileHandler(os.path.join(log_dir, log_name))
    file_handler.setFormatter(formatter)
    
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


def save_results(results, save_dir='results', filename='results.json'):
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, filename)
    
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            existing = json.load(f)
        if existing is not None:
            existing.update(results)
            results = existing
    
    with open(filepath, 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f'Results saved to {filepath}')


def args_to_dict(args):
    return {k: v for k, v in vars(args).items() if not k.startswith('_')}


def generate_experiment_name(args):
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    return f"{args.algorithm}_{args.dataset}_{args.model}_{timestamp}"