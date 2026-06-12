# Federated Learning Framework

一个模块化、可扩展的联邦学习框架，支持 FedAvg 和 FedProx 算法，支持多种公开数据集和自定义数据。

## 📁 项目结构

```
/workspace/
├── fl_framework/           # 核心框架模块
│   ├── __init__.py         # 模块导出
│   ├── base.py             # 联邦学习基类
│   ├── fedavg.py           # FedAvg 算法实现
│   ├── fedprox.py          # FedProx 算法实现
│   ├── datasets.py         # 数据集管理模块
│   ├── models.py           # 模型注册表
│   ├── trainers.py         # 训练器模块
│   ├── args.py             # 参数解析器
│   └── utils.py            # 工具函数
├── main.py                 # 一键训练入口
└── README.md               # 项目文档
```

## 🚀 快速开始

### 安装依赖

```bash
pip install torch torchvision numpy pandas scikit-learn tqdm
```

### 一键启动训练

使用默认配置（MNIST + FedAvg + MLP）：

```bash
python main.py
```

使用 FedProx 算法：

```bash
python main.py --algorithm fedprox --mu 0.01
```

使用 CIFAR-10 数据集：

```bash
python main.py --dataset cifar10 --model cnn_cifar --num_classes 10
```

## ⚙️ 配置参数

### 算法设置
| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--algorithm` | str | fedavg | 算法选择: fedavg/fedprox |

### 数据集设置
| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--dataset` | str | mnist | 数据集: mnist/cifar10/femnist/custom |
| `--data_dir` | str | ./data | 数据存储目录 |

### 模型设置
| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--model` | str | mlp | 模型: mlp/cnn/cnn_cifar/ann |
| `--input_dim` | int | 784 | 输入维度 |
| `--hidden_dim` | int | 256 | 隐藏层维度 |
| `--num_classes` | int | 10 | 类别数（分类任务） |
| `--output_dim` | int | 1 | 输出维度（回归任务） |

### 联邦学习设置
| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--K` | int | 10 | 客户端总数 |
| `--C` | float | 0.5 | 每轮采样率 |
| `--r` | int | 10 | 通信轮数 |
| `--E` | int | 5 | 本地训练轮数 |
| `--B` | int | 32 | 本地批次大小 |

### 优化器设置
| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--optimizer` | str | adam | 优化器: adam/sgd/rmsprop |
| `--lr` | float | 0.01 | 学习率 |
| `--weight_decay` | float | 1e-4 | 权重衰减 |
| `--step_size` | int | 10 | 学习率衰减步长 |
| `--gamma` | float | 0.1 | 学习率衰减因子 |

### FedProx 专用
| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--mu` | float | 0.01 | 近端项系数 |

### 任务类型
| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--task_type` | str | classification | 任务类型: classification/regression |

### 输出设置
| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--save_model` | flag | False | 是否保存模型 |
| `--model_path` | str | ./models | 模型保存目录 |

## 📊 支持的数据集

### 内置数据集（自动下载）
- **MNIST**: 手写数字识别数据集
- **CIFAR-10**: 图像分类数据集
- **FEMNIST**: 联邦学习专用手写数据集

### 自定义数据集

1. 将数据保存为 CSV 格式，每行最后一列为标签
2. 设置参数: `--dataset custom --data_dir /path/to/data`
3. 数据文件命名格式: `client_0.csv`, `client_1.csv`, ... 或直接 `data.csv`

## 🧠 支持的模型

| 模型名称 | 适用场景 | 输入要求 |
|----------|----------|----------|
| `mlp` | 通用全连接网络 | 平展向量 |
| `cnn` | MNIST 图像 | 1x28x28 |
| `cnn_cifar` | CIFAR-10 图像 | 3x32x32 |
| `ann` | 回归任务 | 任意维度 |

## 🔄 支持的算法

### FedAvg
经典联邦平均算法，客户端本地训练后，服务器按数据量加权聚合。

### FedProx
在本地损失函数中加入近端项，解决数据异质性问题：

```
Loss = L(w) + (mu/2) * ||w - w_global||^2
```

## 📈 使用示例

### 示例1: FedAvg + MNIST + MLP

```bash
python main.py \
  --algorithm fedavg \
  --dataset mnist \
  --model mlp \
  --K 10 \
  --C 0.5 \
  --r 10 \
  --E 5 \
  --lr 0.01 \
  --save_model
```

### 示例2: FedProx + CIFAR-10 + CNN

```bash
python main.py \
  --algorithm fedprox \
  --dataset cifar10 \
  --model cnn_cifar \
  --num_classes 10 \
  --K 5 \
  --C 1.0 \
  --r 20 \
  --E 10 \
  --mu 0.1 \
  --lr 0.001
```

### 示例3: 回归任务 + 自定义数据

```bash
python main.py \
  --algorithm fedprox \
  --dataset custom \
  --data_dir ./my_data \
  --model ann \
  --input_dim 28 \
  --output_dim 1 \
  --task_type regression \
  --K 10 \
  --r 30 \
  --E 10 \
  --mu 0.01
```

## 🔌 扩展指南

### 添加新算法

1. 在 `fl_framework/` 下创建新文件（如 `fednew.py`）
2. 继承 `BaseFed` 基类并实现 `aggregation` 方法
3. 在 `fl_framework/__init__.py` 中导出
4. 在 `trainers.py` 中添加对应的训练函数

```python
# fl_framework/fednew.py
from .base import BaseFed

class FedNew(BaseFed):
    def __init__(self, args, model):
        super().__init__(args, model)
        # 自定义初始化
    
    def aggregation(self, selected_clients):
        # 实现自定义聚合逻辑
        pass
```

### 添加新数据集

1. 在 `datasets.py` 中创建新类并使用 `@register_dataset` 装饰器
2. 实现 `load_data` 方法

```python
@register_dataset('my_dataset')
class MyDataset(BaseDataset):
    def load_data(self):
        # 加载数据逻辑
        self.data = ...
        self.targets = ...
```

### 添加新模型

1. 在 `models.py` 中创建新类并使用 `@register_model` 装饰器
2. 继承 `BaseModel` 基类

```python
@register_model('my_model')
class MyModel(BaseModel):
    def __init__(self, ...):
        super().__init__()
        # 定义网络结构
    
    def forward(self, x):
        # 前向传播逻辑
        return x
```

## 📁 输出文件

- `logs/fl_training.log`: 训练日志
- `results/results.json`: 测试结果
- `models/`: 保存的模型文件（需开启 `--save_model`）

## 📝 许可证

MIT License