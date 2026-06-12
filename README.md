# Federated Learning Framework

一个基于策略模式（Strategy Pattern）的联邦学习框架。核心思想是将联邦学习的训练逻辑和聚合逻辑抽象成可插拔的策略模块，新增算法只需添加策略文件，无需修改核心代码。

## 架构概览

```
┌────────────────────────────────────────────────────┐
│                   run.py (入口)                     │
│     --algorithm  |  --config yaml  | --lr ...      │
└──────────────────────────┬─────────────────────────┘
                           ▼
              ┌────────────────────────┐
              │  core/runner.py         │
              │  FederatedRunner        │
              │  (联邦学习流程骨架)     │
              └────────────────────────┘
                           │
        ┌──────────────────┼──────────────────┐
        ▼                  ▼                  ▼
   core/client.py    core/server.py    core/config.py
  (本地训练执行)    (调度+聚合)      (YAML配置加载)
                           │
                  ┌────────┴────────┐
                  ▼                 ▼
           strategies/        strategies/
           trainStrategies/  aggStrategies/
           ├─ basic.py       ├─ weighted_avg.py
           └─ proximal.py    └─ (添加新文件=新增算法)
```

**关键设计点**：一个算法 = 训练策略 + 聚合策略 的组合。新增算法只需在 `strategies/` 下添加一个 Python 文件，无需修改 `core/`。

## 快速开始

### 一键运行

```bash
# 使用 YAML 配置文件（推荐）
python run.py --config fl_framework/configs/fedavg.yaml
python run.py --config fl_framework/configs/fedprox.yaml

# 通过 --algorithm 自动匹配配置
python run.py --algorithm fedavg
python run.py --algorithm fedprox

# 命令行覆盖参数
python run.py --algorithm fedprox --r 20 --E 2 --K 10 --mu 0.01 --lr 0.01
```

### 所有参数

| 参数 | 说明 |
|------|------|
| `--config` | YAML 配置文件路径 |
| `--algorithm` | 算法：`fedavg` / `fedprox` |
| `--dataset` | 数据集：`mnist` / `cifar10` / `custom` |
| `--model` | 模型：`mlp` / `cnn` / `cnn_cifar` / `ann` |
| `--K` | 客户端总数 |
| `--C` | 每轮采样率 (0-1) |
| `--r` | 通信轮数 |
| `--E` | 本地训练轮数 |
| `--B` | 本地批次大小 |
| `--lr` | 学习率 |
| `--mu` | FedProx 近端项系数 |
| `--optimizer` | 优化器：`adam` / `sgd` |
| `--task_type` | 任务：`classification` / `regression` |
| `--save_model` | 保存模型 |
| `--seed` | 随机种子 |
| `--num_workers` | 数据加载线程数 |

## 目录结构

```
/workspace/
├── run.py                        # 一键启动入口
├── fl_framework/
│   ├── core/                     # 核心组件（无需修改）
│   │   ├── runner.py             # FederatedRunner
│   │   ├── client.py             # 客户端执行
│   │   ├── server.py             # 服务器调度/聚合
│   │   └── config.py             # YAML配置加载
│   │
│   ├── strategies/               # 策略层（扩展点）
│   │   ├── base.py               # TrainStrategy / AggStrategy 接口
│   │   ├── registry.py           # 策略自动发现
│   │   ├── trainStrategies/
│   │   │   ├── basic.py          # FedAvg 训练
│   │   │   └── proximal.py       # FedProx 训练
│   │   └── aggStrategies/
│   │       └── weighted_avg.py   # 加权平均聚合
│   │
│   ├── configs/                  # 算法配置文件
│   │   ├── fedavg.yaml
│   │   └── fedprox.yaml
│   │
│   ├── datasets.py               # 数据集加载
│   ├── models.py                 # 模型定义
│   └── utils.py                  # 工具函数
└── README.md
```

## 如何扩展新算法

添加新联邦学习算法（如 FedNova、SCAFFOLD），**只需两步**：

### 步骤 1：添加训练策略（如需要特殊损失）

在 `fl_framework/strategies/trainStrategies/` 下创建 `fednova.py`：

```python
from ..base import TrainStrategy


class FedNovaTrainStrategy(TrainStrategy):
    name = "fednova"

    def __init__(self, config=None):
        super().__init__(config)
        self.eta = self.config.get('eta', 1.0)

    def compute_loss(self, loss_fn, output, target, model, global_model):
        # 实现自定义损失计算
        return loss_fn(output, target)
```

### 步骤 2：添加聚合策略（如需要特殊聚合）

在 `fl_framework/strategies/aggStrategies/` 下创建 `fednova.py`：

```python
import copy
import torch
from ..base import AggStrategy


class FedNovaAggStrategy(AggStrategy):
    name = "fednova"

    def aggregate(self, global_model, client_models, client_sizes, device):
        # 实现自定义聚合逻辑
        aggregated = copy.deepcopy(global_model)
        # ... 自定义逻辑 ...
        return aggregated
```

### 步骤 3：创建配置文件

在 `fl_framework/configs/` 下创建 `fednova.yaml`：

```yaml
algorithm: fednova
name: Federated Normalized Averaging
dataset: mnist
model: mlp
K: 5
C: 0.5
r: 20
E: 2
B: 32
lr: 0.01
optimizer: adam
task_type: classification
num_workers: 0
seed: 42
device: auto

train_strategy:
  type: fednova    # 使用新训练策略
  eta: 1.0

agg_strategy:
  type: fednova    # 使用新聚合策略

data_dir: ./data
save_model: false
model_path: ./models
```

### 步骤 4：运行

```bash
python run.py --config fl_framework/configs/fednova.yaml
```

**就是这样**，无需修改 `core/` 中的任何代码！策略会被 `registry.py` 自动发现并注册。

## 自定义数据集

将 CSV 文件放在 `data/` 目录下，然后：

```yaml
# custom.yaml
algorithm: fedprox
dataset: custom
data_dir: ./data
model: ann
input_dim: 28
output_dim: 1
task_type: regression
# ...
```

```bash
python run.py --config fl_framework/configs/custom.yaml
```

CSV 格式：每行最后一列为标签，其余为特征。

## 测试结果（MNIST, 5 client, 3 rounds, 1 epoch）

| 算法 | 训练策略 | 聚合策略 | 准确率 |
|------|----------|----------|--------|
| FedAvg | basic | weighted_avg | ~94% |
| FedProx (mu=0.1) | proximal | weighted_avg | ~93% |

## 核心模块说明

### core/runner.py
定义联邦学习流程：`选择客户端 → 分发模型 → 本地训练 → 聚合模型 → 评估`。算法相关的逻辑通过策略接口调用，不写死具体算法。

### core/client.py
每个客户端的本地训练执行器。它**不关心**具体算法，只是调用 TrainStrategy.compute_loss()。

### core/server.py
负责客户端调度和模型聚合。聚合逻辑通过 AggStrategy.aggregate() 调用。

### strategies/base.py
定义 TrainStrategy 和 AggStrategy 两个接口类。新算法只需继承这两个接口并实现对应方法。

### strategies/registry.py
自动扫描 `trainStrategies/` 和 `aggStrategies/` 目录，注册所有实现了策略接口的类。

## 依赖

```bash
pip install torch torchvision pyyaml
```
