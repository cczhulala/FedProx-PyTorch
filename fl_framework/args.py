# -*- coding:utf-8 -*-
"""
Argument Parser Module
Handles all configurable parameters for federated learning experiments
"""
import argparse
import torch


def args_parser():
    parser = argparse.ArgumentParser(description='Federated Learning Framework')
    
    # Algorithm settings
    parser.add_argument('--algorithm', type=str, default='fedavg', 
                        choices=['fedavg', 'fedprox'], help='Federated learning algorithm')
    
    # Dataset settings
    parser.add_argument('--dataset', type=str, default='mnist',
                        choices=['mnist', 'cifar10', 'femnist', 'custom'], help='Dataset name')
    parser.add_argument('--data_dir', type=str, default='./data', help='Data directory')
    
    # Model settings
    parser.add_argument('--model', type=str, default='mlp',
                        choices=['mlp', 'cnn', 'cnn_cifar', 'ann'], help='Model architecture')
    parser.add_argument('--input_dim', type=int, default=784, help='Input dimension')
    parser.add_argument('--hidden_dim', type=int, default=256, help='Hidden dimension')
    parser.add_argument('--num_classes', type=int, default=10, help='Number of classes')
    parser.add_argument('--output_dim', type=int, default=1, help='Output dimension for regression')
    
    # Federated learning settings
    parser.add_argument('--K', type=int, default=10, help='Number of total clients')
    parser.add_argument('--C', type=float, default=0.5, help='Client sampling rate')
    parser.add_argument('--r', type=int, default=10, help='Number of communication rounds')
    parser.add_argument('--E', type=int, default=5, help='Number of local epochs')
    parser.add_argument('--B', type=int, default=32, help='Local batch size')
    
    # Optimization settings
    parser.add_argument('--optimizer', type=str, default='adam',
                        choices=['adam', 'sgd', 'rmsprop'], help='Optimizer type')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--step_size', type=int, default=10, help='Step size for scheduler')
    parser.add_argument('--gamma', type=float, default=0.1, help='Gamma for scheduler')
    
    # FedProx specific
    parser.add_argument('--mu', type=float, default=0.01, help='Proximal term constant')
    
    # Task type
    parser.add_argument('--task_type', type=str, default='classification',
                        choices=['classification', 'regression'], help='Task type')
    
    # Device settings
    parser.add_argument('--device', default=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                        help='Device to use for training')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loader workers')
    
    # Evaluation settings
    parser.add_argument('--eval_interval', type=int, default=5, help='Evaluation interval (rounds)')
    
    # Seed for reproducibility
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    # Output settings
    parser.add_argument('--save_model', action='store_true', help='Save trained model')
    parser.add_argument('--model_path', type=str, default='./models', help='Model save directory')
    
    args = parser.parse_args()
    
    return args