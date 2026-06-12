# -*- coding:utf-8 -*-
"""
Trainer Module
Provides training and testing functions for federated learning
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm


def get_optimizer(args, model):
    if args.optimizer == 'adam':
        return optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer == 'sgd':
        return optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    elif args.optimizer == 'rmsprop':
        return optim.RMSprop(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")


def train_fn_prox(args, model, global_model, client_id=0, mu=0.01):
    model.train()
    
    if hasattr(args, 'client_data'):
        train_loader = args.client_data[client_id]['train']
        model.data_size = args.client_data[client_id]['data_size']
    else:
        raise ValueError("args.client_data is required for training")
    
    global_model_copy = copy.deepcopy(global_model)
    optimizer = get_optimizer(args, model)
    
    if hasattr(args, 'step_size'):
        scheduler = StepLR(optimizer, step_size=args.step_size, gamma=args.gamma if hasattr(args, 'gamma') else 0.1)
    
    if args.task_type == 'classification':
        loss_fn = nn.CrossEntropyLoss().to(args.device)
    elif args.task_type == 'regression':
        loss_fn = nn.MSELoss().to(args.device)
    else:
        loss_fn = nn.MSELoss().to(args.device)
    
    best_model = None
    min_val_loss = float('inf')
    
    for epoch in range(args.E):
        train_loss = []
        for data, target in train_loader:
            data, target = data.to(args.device), target.to(args.device)
            
            optimizer.zero_grad()
            output = model(data)
            
            proximal_term = 0.0
            for w, w_t in zip(model.parameters(), global_model_copy.parameters()):
                proximal_term += (w - w_t).norm(2)
            
            loss = loss_fn(output, target) + (mu / 2) * proximal_term
            train_loss.append(loss.item())
            
            loss.backward()
            optimizer.step()
        
        if hasattr(args, 'step_size'):
            scheduler.step()
        
        avg_loss = np.mean(train_loss)
        print(f'Client {client_id} Epoch {epoch+1}/{args.E} Loss: {avg_loss:.6f}')
        
        if avg_loss < min_val_loss:
            min_val_loss = avg_loss
            best_model = copy.deepcopy(model)
    
    return best_model if best_model else model


def train_fn_avg(args, model, global_model, client_id=0, **kwargs):
    model.train()
    
    if hasattr(args, 'client_data'):
        train_loader = args.client_data[client_id]['train']
        model.data_size = args.client_data[client_id]['data_size']
    else:
        raise ValueError("args.client_data is required for training")
    
    optimizer = get_optimizer(args, model)
    
    if hasattr(args, 'step_size'):
        scheduler = StepLR(optimizer, step_size=args.step_size, gamma=args.gamma if hasattr(args, 'gamma') else 0.1)
    
    if args.task_type == 'classification':
        loss_fn = nn.CrossEntropyLoss().to(args.device)
    elif args.task_type == 'regression':
        loss_fn = nn.MSELoss().to(args.device)
    else:
        loss_fn = nn.MSELoss().to(args.device)
    
    best_model = None
    min_val_loss = float('inf')
    
    for epoch in range(args.E):
        train_loss = []
        for data, target in train_loader:
            data, target = data.to(args.device), target.to(args.device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = loss_fn(output, target)
            train_loss.append(loss.item())
            
            loss.backward()
            optimizer.step()
        
        if hasattr(args, 'step_size'):
            scheduler.step()
        
        avg_loss = np.mean(train_loss)
        print(f'Client {client_id} Epoch {epoch+1}/{args.E} Loss: {avg_loss:.6f}')
        
        if avg_loss < min_val_loss:
            min_val_loss = avg_loss
            best_model = copy.deepcopy(model)
    
    return best_model if best_model else model


def test_fn(args, model):
    model.eval()
    
    if hasattr(args, 'client_data'):
        test_loaders = [client['test'] for client in args.client_data]
    else:
        raise ValueError("args.client_data is required for testing")
    
    total_correct = 0
    total_samples = 0
    total_loss = 0.0
    
    if args.task_type == 'classification':
        loss_fn = nn.CrossEntropyLoss().to(args.device)
    elif args.task_type == 'regression':
        loss_fn = nn.MSELoss().to(args.device)
    else:
        loss_fn = nn.MSELoss().to(args.device)
    
    with torch.no_grad():
        for test_loader in test_loaders:
            for data, target in test_loader:
                data, target = data.to(args.device), target.to(args.device)
                output = model(data)
                
                if args.task_type == 'classification':
                    pred = output.argmax(dim=1, keepdim=True)
                    total_correct += pred.eq(target.view_as(pred)).sum().item()
                else:
                    total_loss += loss_fn(output, target).item() * len(data)
                
                total_samples += len(data)
    
    if args.task_type == 'classification':
        accuracy = total_correct / total_samples
        print(f'Global Test Accuracy: {accuracy:.4f}')
        return {'accuracy': accuracy}
    else:
        rmse = np.sqrt(total_loss / total_samples)
        print(f'Global Test RMSE: {rmse:.6f}')
        return {'rmse': rmse}


def get_trainer(algorithm):
    if algorithm == 'fedprox':
        return train_fn_prox
    elif algorithm == 'fedavg':
        return train_fn_avg
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")