# OFGA: Harmful Training Sample Identification

本项目研究训练数据中的噪声标签和有害样本识别，包含基于梯度异常、表征一致性、直接噪声检测和 influence function 的多类方法，并在图像分类与自然语言处理任务上进行删除样本后的重训练比较。

代码按实验场景分为三个目录：

| 目录 | 数据与模型 | 主要内容 |
| --- | --- | --- |
| [`cifar-10-100n`](./cifar-10-100n/) | CIFAR-10N、CIFAR-100N；ResNet34 | OFA/OFGA、直接基线、influence 基线、噪声样本可视化和统一耗时测试 |
| [`complex-datasets-experiments`](./complex-datasets-experiments/) | Tiny-ImageNet Noise、Clothing1M Subset | 面向更大图像数据集的 OFA、直接基线和 influence 实验 |
| [`nlp`](./nlp/) | GLUE + RoBERTa/LoRA；生成任务 + LLM/LoRA | NLP 标签噪声、样本选择、influence/OGA/OFA/OFGA 实验与结果绘图 |

## 方法概览

仓库中的实验主要覆盖：

- **OGA**：根据每个训练样本的梯度表示进行异常检测。
- **OFA**：使用 Energy、类平衡 KNN、L1/L2 等表征一致性分数识别可疑样本。
- **Direct baselines**：Cleanlab、EL2N、Prototype、Deep-kNN。
- **Influence baselines**：Identity/Gradient Tracing、DataInf、LiSSA、Self-DataInf、Self-LiSSA。
- **Retraining evaluation**：删除不同方法选出的样本后重新训练并比较性能。

## 环境

图像实验的主要依赖包括：

```text
torch torchvision numpy pandas scipy scikit-learn cleanlab
matplotlib tqdm Pillow
```

NLP 实验还使用：

```text
transformers datasets evaluate peft trl accelerate argh
```

## 1. CIFAR-10N/CIFAR-100N

完整说明见 [`cifar-10-100n/README.md`](./cifar-10-100n/README.md)。所有命令应从该目录运行：

```bash
cd cifar-10-100n
```

主要脚本：

| 脚本 | 功能 |
| --- | --- |
| `OFA-experiment.py` | OGA、Energy、OFA-KNN、L1、L2 比较 |
| `OFA_direct_baselines.py` | Cleanlab、EL2N、Prototype、Deep-kNN |
| `baseline-experiment-influence.py` | Influence baselines |
| `ofa_noisy_examples.py` | 从头训练并导出真实噪声样本图 |
| `train.py` | 训练并保存可复用的 CIFAR-10N ResNet34 权重 |
| `visualize_ofa_noisy_examples.py` | 从已有权重导出 OFA 噪声样本图 |
| `benchmark_methods.py` | 统一统计各方法的特征提取和计算时间 |

OFA 示例：

```bash
python OFA-experiment.py \
  --dataset cifar10 \
  --noise_type aggre \
  --is_human \
  --compare_retrain \
  --retrain_methods oga,energy,knn,l1,l2 \
  --knn_backend cuda \
  --knn_k 10 \
  --seed 42
```

`OFA-experiment.py` 支持两种精确 KNN 后端：

```bash
# 分块精确 CUDA KNN，默认后端
--knn_backend cuda --knn_query_batch_size 2048

# 慢速 sklearn 暴力 KNN
--knn_backend sklearn
```

训练一次并复用权重：

```bash
python train.py --noise_type aggre --seed 42

python visualize_ofa_noisy_examples.py \
  --weights ./weights/resnet_cifar10_aggre_42.pt \
  --noise_type aggre \
  --trim_method knn \
  --num_examples 10

python benchmark_methods.py \
  --weights ./weights/resnet_cifar10_aggre_42.pt \
  --noise_type aggre
```

人工噪声标签位于 `cifar-10-100n/data/`；原始 CIFAR 数据默认下载或读取自 `~/data/`。

## 2. Complex Image Datasets

完整说明见 [`complex-datasets-experiments/README.md`](./complex-datasets-experiments/README.md)。从该目录运行：

```bash
cd complex-datasets-experiments
```

当前数据支持情况：

| 数据集 | 状态 | 说明 |
| --- | --- | --- |
| Tiny-ImageNet Noise | 已实现 | 200 类、100,000 个训练样本；加载时生成确定性的类依赖噪声 |

Tiny-ImageNet OFA 示例：

```bash
python OFA-experiment-complex.py \
  --dataset tiny-imagenet-noise \
  --noise_type clean \
  --compare_retrain \
  --retrain_methods oga,knn,l1,l2 \
  --knn_backend cuda \
  --knn_k 10 \
  --report_dir ./reports_tiny_ofa \
  --seed 2025 \
  --contamination 0.05
```

可通过环境变量控制数据规模和计算成本：

```bash
# Tiny-ImageNet 类依赖噪声率
TINY_IMAGENET_NOISE_RATE=0.2 python OFA-experiment-complex.py ...
```

完整 Tiny-ImageNet influence 需要很大的内存，默认会阻止误运行。仅在确认资源足够后启用：

```bash
ALLOW_LARGE_INFLUENCE=1 python baseline-experiment-influence-complex.py ...
```

数据根目录可通过 `--noise_path /path/to/dataset/root` 覆盖。

## 3. NLP Experiments

`nlp` 目录包含两组实验。

### RoBERTa + GLUE

GLUE 标签噪声实验覆盖 QNLI、SST-2、QQP 和 MRPC，使用 RoBERTa-large 与 LoRA 微调：

| 脚本 | 功能 |
| --- | --- |
| `ROBERTA_SELECTION_1.py` | 原始 RoBERTa 样本选择与重训练流程 |
| `ROBERTA_SELECTION_1_LATEST.py` | 汇总后的基线比较流程 |
| `ROBERTA_SELECTION_1_ofa.py` | OFA 表征样本选择实验 |
| `ROBERTA_SELECTION_1_ofga.py` | OFGA 梯度与表征门控实验 |
| `ROBERTA_SELECTION_2*.py` | 读取保存的 pickle 结果并绘制汇总图 |

这些脚本当前使用文件内部配置，而不是统一命令行参数。运行前需要修改脚本中的：

```python
model_name_or_path = "roberta-large"
task = "qnli"  # qnli, sst2, qqp, mrpc
noise_ratio = 0.2
batch_size = 32
```

然后从 `nlp` 目录运行，例如：

```bash
cd nlp
python ROBERTA_SELECTION_1_ofa.py
python ROBERTA_SELECTION_1_ofga.py
```

结果默认保存在 `saved_figs_roberta/` 和 `saved_ofa_roberta/`。

### LLM Influence Identification

LLM 实验覆盖 `grammars`、`math_with_reason` 和 `math_without_reason` 三类生成任务：

| 脚本 | 功能 |
| --- | --- |
| `LLM_INFL_ID_1.py` | 加载/微调 LLM、提取 LoRA 梯度并计算 influence |
| `LLM_INFL_ID_2.py` | 对保存梯度执行随机投影和 OGA |
| `LLM_INFL_ID_3.py` | 加载预测结果并绘制热图 |

`LLM_INFL_ID_1.py` 中的 `base_path`、`project_path` 和 `DATASET` 需要根据本机模型与数据位置修改。梯度与图片分别写入 `saved_grads/` 和 `saved_figs_llm/`。

`nlp/src/` 提供数据加载、LoRA 模型、influence engine、实验配置和 launcher。GLUE 数据由 Hugging Face `datasets` 加载，因此首次运行需要网络访问或已准备好的本地缓存。

## 输出与复现

各实验通常会生成：

- CSV/XLSX 指标与方法耗时表
- k-sweep 或删除比例比较图
- 删除样本后的重训练准确率
- 噪声样本示例图
- NLP pickle、NumPy 和梯度缓存

随机种子、噪声比例、删除比例、训练轮数和模型路径都会影响结果。复现实验时应记录完整命令、环境变量、依赖版本和 GPU 型号。
