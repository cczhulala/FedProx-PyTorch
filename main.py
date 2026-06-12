# -*- coding:utf-8 -*-
"""
Main Entry Point for Federated Learning Framework
Supports one-click training with configurable hyperparameters
"""
import torch

from fl_framework import FedAvg, FedProx, get_model, get_trainer, test_fn
from fl_framework.args import args_parser
from fl_framework.datasets import partition_data
from fl_framework.utils import setup_logger, save_results, generate_experiment_name


def main():
    args = args_parser()
    
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    logger = setup_logger()
    logger.info(f"Starting {args.algorithm} experiment on {args.dataset}")
    
    args.client_data = partition_data(args)
    logger.info(f"Data partitioned to {args.K} clients")
    
    model = get_model(args)
    logger.info(f"Model initialized: {args.model}")
    
    if args.algorithm == 'fedavg':
        fl_algorithm = FedAvg(args, model)
    elif args.algorithm == 'fedprox':
        fl_algorithm = FedProx(args, model)
    else:
        raise ValueError(f"Unknown algorithm: {args.algorithm}")
    
    train_fn = get_trainer(args.algorithm)
    
    logger.info(f"Starting training for {args.r} rounds...")
    fl_algorithm.server(train_fn, test_fn)
    
    logger.info("Training completed. Running final test...")
    results = fl_algorithm.global_test(test_fn)
    
    if args.save_model:
        import os
        os.makedirs(args.model_path, exist_ok=True)
        model_name = generate_experiment_name(args) + '.pth'
        fl_algorithm.save_model(os.path.join(args.model_path, model_name))
    
    save_results(results)
    logger.info("Experiment completed successfully!")


if __name__ == '__main__':
    main()