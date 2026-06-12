# -*- coding:utf-8 -*-
"""
Model Registry
Supports multiple neural network architectures for federated learning
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_REGISTRY = {}


def register_model(name):
    def decorator(cls):
        MODEL_REGISTRY[name] = cls
        return cls
    return decorator


class BaseModel(nn.Module):
    def __init__(self):
        super().__init__()


@register_model('mlp')
class MLP(BaseModel):
    def __init__(self, input_dim=784, hidden_dim=256, output_dim=10):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


@register_model('cnn')
class CNN(BaseModel):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)
        self.fc1 = nn.Linear(64 * 7 * 7, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2(x), 2))
        x = x.view(-1, 64 * 7 * 7)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


@register_model('cnn_cifar')
class CNNCIFAR(BaseModel):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(128 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, 128 * 4 * 4)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


@register_model('ann')
class ANN(BaseModel):
    def __init__(self, input_dim=28, hidden_dim=20, output_dim=1):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = torch.sigmoid(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))
        x = torch.sigmoid(self.fc3(x))
        return self.fc4(x)


def get_model(args, model_name=None):
    model_name = model_name or getattr(args, 'model', 'mlp')

    if model_name not in MODEL_REGISTRY:
        available = ', '.join(MODEL_REGISTRY.keys())
        raise ValueError(f"Unknown model '{model_name}'. Available: {available}")

    model_class = MODEL_REGISTRY[model_name]

    if model_name == 'mlp':
        return model_class(
            input_dim=getattr(args, 'input_dim', 784),
            hidden_dim=getattr(args, 'hidden_dim', 256),
            output_dim=getattr(args, 'num_classes', 10)
        )
    elif model_name == 'cnn':
        return model_class(num_classes=getattr(args, 'num_classes', 10))
    elif model_name == 'cnn_cifar':
        return model_class(num_classes=getattr(args, 'num_classes', 10))
    elif model_name == 'ann':
        return model_class(
            input_dim=getattr(args, 'input_dim', 28),
            hidden_dim=getattr(args, 'hidden_dim', 20),
            output_dim=getattr(args, 'output_dim', 1)
        )

    return model_class()
