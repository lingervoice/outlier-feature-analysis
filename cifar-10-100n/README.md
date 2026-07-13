# OFA（First Edition）

本目录包含 CIFAR-10N/CIFAR-100N 上的有害训练样本识别、基线比较、删除后重训练、噪声样本可视化和运行时间测试程序。

所有命令均应在本目录执行：

```bash
cd ./cifar-10-100n
```

## 1. 环境与数据

程序依赖支持 CUDA 的 PyTorch，并使用以下主要 Python 包：

- `torch`、`torchvision`
- `numpy`、`pandas`
- `scikit-learn`、`cleanlab`
- `matplotlib`、`tqdm`、`Pillow`

人工噪声标签文件位于：

```text
data/CIFAR-10_human.pt
data/CIFAR-100_human.pt
```

原始 CIFAR 数据默认下载或读取自 `~/data/`。常用数据集与噪声类型如下：

| 数据集 | `--dataset` | `--noise_type` |
| --- | --- | --- |
| CIFAR-10N Aggregate | `cifar10` | `aggre` |
| CIFAR-10N Worst | `cifar10` | `worst` |
| CIFAR-10N Random 1/2/3 | `cifar10` | `rand1` / `rand2` / `rand3` |
| CIFAR-100N Noisy | `cifar100` | `noisy100` |
| CIFAR-10/100 Clean | `cifar10` / `cifar100` | `clean` / `clean100` |

使用 CIFAR-N 人工标签时添加 `--is_human`。

## 2. 主要程序

| 程序 | 用途 |
| --- | --- |
| `OFA-experiment.py` | 比较 OGA、Energy、OFA-KNN、L1、L2，并可重训练 |
| `OFA_direct_baselines.py` | 比较 Cleanlab、EL2N、Prototype、Deep-kNN |
| `baseline-experiment-influence.py` | 运行 Identity、DataInf、LiSSA 等 influence baselines |
| `ofa_noisy_examples.py` | 从头训练并只导出 OFA 识别出的真实噪声样本图 |
| `train.py` | 单独训练 CIFAR-10N ResNet34 并保存可复用 checkpoint |
| `visualize_ofa_noisy_examples.py` | 加载 checkpoint 并导出 OFA 噪声样本图 |
| `benchmark_methods.py` | 加载 checkpoint，统一统计各方法的特征提取和计算时间 |

## 3. OFA 实验

### CIFAR-10N

```bash
python OFA-experiment.py \
  --dataset cifar10 \
  --noise_type worst \
  --is_human \
  --compare_retrain \
  --retrain_methods oga,energy,knn,l1,l2 \
  --knn_k 10 \
  --knn_backend cuda \
  --seed 2400
```

### CIFAR-100N

```bash
python OFA-experiment.py \
  --dataset cifar100 \
  --noise_type noisy100 \
  --is_human \
  --compare_retrain \
  --retrain_methods oga,energy,knn,l1,l2 \
  --knn_k 10 \
  --knn_backend cuda \
  --seed 42
```

### OFA-KNN 后端

`OFA-experiment.py` 默认使用分块精确 CUDA 余弦 KNN。该实现使用精确矩阵乘法和 `topk`，不是近似 KNN：

```bash
--knn_backend cuda --knn_query_batch_size 2048
```

显存不足时可减小批大小：

```bash
--knn_backend cuda --knn_query_batch_size 1024
```

需要使用慢速 sklearn 暴力 KNN 时：

```bash
--knn_backend sklearn
```

两种后端均使用相同的特征标准化、通道选择、同类自身排除和局部密度公式。

OFA 报告默认写入 `./ofa_reports_k025`，包括 q-sweep 指标、方法比较图和可选的重训练结果。

## 4. Influence Baselines

```bash
python baseline-experiment-influence.py \
  --dataset cifar10 \
  --noise_type aggre \
  --is_human \
  --seed 42
```

## 5. Direct Baselines

以下示例在 CIFAR-100N 上比较 Cleanlab、EL2N、Prototype 和 Deep-kNN，并执行重训练：

```bash
python OFA_direct_baselines.py \
  --dataset cifar100 \
  --noise_type noisy100 \
  --is_human \
  --compare_retrain \
  --retrain_methods cleanlab,el2n,prototype,deep_knn \
  --report_dir ./ofa_direct_baseline_reports \
  --seed 2024 \
  --contamination 0.125
```

主要输出包括：

- 汇总结果工作簿 `*_direct_baseline_results.xlsx`
- Precision、Recall、FPR 图片
- 各方法评分时间
- 使用 `--compare_retrain` 时的重训练结果

## 6. 复用预训练权重

该流程将训练、样本展示和方法计时分离，避免每次分析都重新训练模型。目前只支持 CIFAR-10N ResNet34。

### 6.1 训练并保存 ResNet34

```bash
python train.py --noise_type aggre --seed 42
```

默认 checkpoint 为：

```text
weights/resnet_cifar10_aggre_42.pt
```

checkpoint 包含：

- ResNet34 最终模型权重
- 数据集、噪声类型、随机种子和训练参数
- 前 10 个 epoch 的 EL2N 训练动态

可通过 `--weights_dir` 修改保存目录，通过 `--el2n_epochs` 修改 EL2N 累积轮数。

### 6.2 加载权重并导出 OFA 样本图

```bash
python visualize_ofa_noisy_examples.py \
  --weights ./weights/resnet_cifar10_aggre_42.pt \
  --noise_type aggre \
  --trim_method knn \
  --contamination 0.05 \
  --num_examples 10
```

程序加载 checkpoint，在完整训练集上计算与 OFA 相同的表征分数，保存一张 PNG 后退出。默认输出目录为 `./outputs`。

### 6.3 加载权重并统计方法耗时

```bash
python benchmark_methods.py \
  --weights ./weights/resnet_cifar10_aggre_42.pt \
  --noise_type aggre
```

输出 CSV 分别记录：

- `feature_extraction_s`：特征提取时间
- `computation_s`：方法自身计算时间
- `total_s`：两者之和

使用相同特征的方法共享同一个特征提取时间。OGA 和 influence 方法共享最后一层梯度提取时间。Energy 支线不参与计时比较。

计时方法包括：

| 来源 | 方法 |
| --- | --- |
| `OFA-experiment.py` | OGA、OFA-KNN、L2、L1 |
| `OFA_direct_baselines.py` | Cleanlab、EL2N、Prototype、Deep-kNN |
| `baseline-experiment-influence.py` | Identity、DataInf、LiSSA、Self-DataInf、Self-LiSSA |

benchmark 中 OFA-KNN 默认使用分块精确 CUDA 余弦搜索。显存不足时：

```bash
python benchmark_methods.py \
  --weights ./weights/resnet_cifar10_aggre_42.pt \
  --noise_type aggre \
  --ofa_knn_query_batch_size 1024
```

首次使用 CUDA OFA-KNN 时，可以额外运行一次 sklearn 精确结果校验：

```bash
python benchmark_methods.py \
  --weights ./weights/resnet_cifar10_aggre_42.pt \
  --noise_type aggre \
  --verify_ofa_knn
```

校验计算不计入 CSV，但因为还会运行一次 CPU sklearn KNN，所以耗时较长。

最后一层梯度默认使用精确的 5120 维表示。内存或运行时间不足时，可显式启用随机投影：

```bash
python benchmark_methods.py \
  --weights ./weights/resnet_cifar10_aggre_42.pt \
  --noise_type aggre \
  --gradient_projection_dim 512
```

随机投影会改变梯度方法的输入表示，因此属于速度/内存与精确性的折中；OFA-KNN 仍保持精确搜索。

