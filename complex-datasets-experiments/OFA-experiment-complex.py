# -*- coding:utf-8 -*-
import os
import torch
import torch.nn.functional as F
from torch.autograd import Variable
from data.datasets import input_dataset
from models import *
import argparse
import numpy as np
import matplotlib.pyplot as plt
import time
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

import random
from torch.utils.data import DataLoader
from torch.utils.data.sampler import RandomSampler
from typing import Optional, Sized, Iterator

from tqdm import tqdm

from torch import autograd

# from pyod.models.iforest import IForest
from sklearn.ensemble import IsolationForest
import csv
from sklearn.neighbors import NearestNeighbors

from sklearn.manifold import TSNE
from sklearn.random_projection import SparseRandomProjection

parser = argparse.ArgumentParser()
parser.add_argument('--contamination', type=float, default=0.025)
parser.add_argument('--lr', type=float, default=0.01)
parser.add_argument('--noise_type', type=str, help='clean, aggre, worst, rand1, rand2, rand3, clean100, noisy100',
                    default='clean')
parser.add_argument('--noise_path', type=str, help='path of CIFAR-10_human.pt', default=None)
parser.add_argument('--dataset', type=str, help=' cifar10 or cifar100', default='cifar10')
parser.add_argument('--n_epoch', type=int, default=50)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--print_freq', type=int, default=50)
parser.add_argument('--num_workers', type=int, default=4, help='how many subprocesses to use for data loading')
parser.add_argument('--is_human', action='store_true', default=False)

parser.add_argument('--save_k_sweep', action='store_true', default=True,
                    help='save k-sweep metrics and plots')
parser.add_argument('--out_dir', type=str, default="./ofa_reports_k025",
                    help='output directory for k-sweep reports')

parser.add_argument('--k_list', type=str, default="0.002,0.005,0.01,0.02,0.05,0.1",
                    help='comma-separated ratios for k sweep')
parser.add_argument('--report_dir', type=str, default='./ofa_reports',
                    help='directory to save k-sweep reports')

parser.add_argument('--trim_method', type=str, default='knn',
                    help='final trimming method: oga, energy, knn, l2, l1')
parser.add_argument('--knn_k', type=int, default=10,
                    help='k for class-balanced KNN consistency')
parser.add_argument('--knn_backend', type=str, choices=('cuda', 'sklearn'), default='cuda',
                    help='exact KNN backend: blockwise CUDA or sklearn brute force')
parser.add_argument('--knn_query_batch_size', type=int, default=2048,
                    help='query batch size for exact blockwise CUDA KNN')
parser.add_argument('--huber_delta', type=float, default=1.5,
                    help='Huber delta for robust class-conditional energy')
parser.add_argument('--channel_keep_ratio', type=float, default=1.0,
                    help='keep top ratio of discriminative channels, 1.0 means keep all')
parser.add_argument('--feature_batch_size', type=int, default=128,
                    help='batch size for feature extraction')

parser.add_argument('--compare_retrain', action='store_true', default=False,
                    help='retrain and compare OGA / energy / knn / l2 / l1 selected datasets')
parser.add_argument('--retrain_methods', type=str, default='oga,energy,knn,l2,l1',
                    help='comma separated methods to retrain, choices: oga,energy,knn,l2,l1')
parser.add_argument('--save_compare_csv', action='store_true', default=True,
                    help='save compare metrics and retrain results')

# Adjust learning rate and for SGD Optimizer
def adjust_learning_rate(optimizer, epoch, alpha_plan):
    for param_group in optimizer.param_groups:
        param_group['lr'] = alpha_plan[epoch]


def accuracy(logit, target, topk=(1,)):
    """Computes the precision@k for the specified values of k"""
    output = F.softmax(logit, dim=1)
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.reshape(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


# Train the Model
def train(epoch, train_loader, model, optimizer):
    train_total = 0
    train_correct = 0

    for i, (images, labels, indexes) in enumerate(train_loader):
        batch_size = labels.size(0)

        images = Variable(images).cuda()
        labels = Variable(labels).cuda()

        # Forward + Backward + Optimize
        logits = model(images)

        prec, _ = accuracy(logits, labels, topk=(1, 5))
        prec_value = float(prec.item())
        train_total += 1
        train_correct += prec_value
        loss = F.cross_entropy(logits, labels, reduction='mean')

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (i + 1) % args.print_freq == 0:
            print('Epoch [%d/%d], Iter [%d/%d] Training Accuracy: %.4F, Loss: %.4f'
                  % (epoch + 1, args.n_epoch, i + 1, len(train_loader.dataset) // batch_size,
                     prec_value, loss.item()))

    train_acc = float(train_correct) / float(train_total)
    return train_acc


# Evaluate the Model
def evaluate(test_loader, model):
    model.eval()  # Change model to 'eval' mode.
    correct = 0
    total = 0
    for images, labels, _ in test_loader:
        images = Variable(images).cuda()
        logits = model(images)
        outputs = F.softmax(logits, dim=1)
        _, pred = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (pred.cpu() == labels).sum()
    acc = 100 * float(correct) / float(total)

    return acc


class RemovalSampler(RandomSampler):
    r"""Sample elements randomly.
    Not everything from RandomSampler is implemented.

    Args:
        data_source (Dataset): dataset to sample from
        forbidden  (Optional[list]): list of forbidden numbers
    """
    data_source: Sized
    forbidden: Optional[list]

    def __init__(self, data_source: Sized, forbidden: Optional[list] = []) -> None:
        super().__init__(data_source)
        self.data_source = data_source
        self.forbidden = forbidden
        self.refill()

    def remove(self, new_forbidden):
        # Remove numbers from the available indices
        for num in new_forbidden:
            if not (num in self.forbidden):
                self.forbidden.append(num)
        self._remove(new_forbidden)

    def _remove(self, to_remove):
        # Remove numbers just for this epoch
        for num in to_remove:
            if num in self.idx:
                self.idx.remove(num)

        self._num_samples = len(self.idx)

    def refill(self):
        # Refill the indices after iterating through the entire DataLoader
        self.idx = list(range(len(self.data_source)))
        self._remove(self.forbidden)

    def __iter__(self) -> Iterator[int]:
        for _ in range(self.num_samples // 32):
            batch = random.sample(self.idx, 32)
            self._remove(batch)
            yield from batch
        yield from random.sample(self.idx, self.num_samples % 32)
        self.refill()


def sample_remove_dataloader(ds, idx_list, bs=128):
    sampler = RemovalSampler(ds, forbidden=idx_list)

    dl = DataLoader(dataset=train_dataset,
                    batch_size=bs,
                    num_workers=args.num_workers,
                    shuffle=False,  # True originally
                    drop_last=False,
                    sampler=sampler)
    return dl


def plot_grad(grads, od_idxs, figname):
    plt.clf()

    for i, g in enumerate(grads):
        if i in od_idxs:
            plt.scatter(g[0], g[1], color='tab:purple', marker='X', s=75, edgecolor='black')
            continue

        plt.scatter(g[0], g[1], color='tab:purple', marker='o')

    plt.xlabel('Gradient Value (Projection 1)')
    plt.ylabel('Gradient Value (Projection 2)')
    o_point = Line2D([0], [0], label='Predicted Non-outlier', marker='o', markersize=10, markerfacecolor='tab:purple',
                     markeredgecolor='tab:purple', linestyle='')
    x_point = Line2D([0], [0], label='Predicted Outlier', marker='X', markersize=10, markerfacecolor='tab:purple',
                     markeredgecolor='black', linestyle='')

    plt.legend(bbox_to_anchor=(1.5, 0.5), handles=[o_point, x_point])

    plt.savefig(figname, dpi=300, bbox_inches='tight')


import pandas as pd


def k_sweep_metrics(outlier_scores, noise_or_not, k_ratios):
    """
    outlier_scores: np.array, 越大越“更离群/更可疑”
    noise_or_not: np.array(bool), True 表示该样本是噪声/错标
    k_ratios: list[float], e.g. [0.005, 0.01, 0.05]
    """
    N = len(outlier_scores)
    noise_or_not = np.array(noise_or_not).astype(bool)
    n_noisy = int(noise_or_not.sum())
    n_clean = N - n_noisy

    # 按可疑程度排序（从最可疑到最不）
    order = np.argsort(outlier_scores)[::-1]

    rows = []
    for kr in k_ratios:
        k = max(1, int(round(N * kr)))
        sel = order[:k]  # 选择 top-k 可疑样本（模拟“删掉这些样本”）
        tp = int(noise_or_not[sel].sum())  # 删掉的噪声数
        fp = k - tp  # 误删干净数
        fn = n_noisy - tp  # 没删到的噪声数
        tn = n_clean - fp

        precision = tp / max(k, 1)
        recall = tp / max(n_noisy, 1)
        fpr = fp / max(n_clean, 1)

        rows.append({
            "k_ratio": kr,
            "k": k,
            "TP_noisy_deleted": tp,
            "FP_clean_deleted": fp,
            "FN_noisy_kept": fn,
            "TN_clean_kept": tn,
            "precision": precision,
            "recall": recall,
            "fpr": fpr
        })
    return pd.DataFrame(rows)


def plot_k_sweep(df, out_dir, tag):
    os.makedirs(out_dir, exist_ok=True)

    # 三条曲线：precision/recall/fpr vs k_ratio
    plt.figure(figsize=(7, 4))
    x = df["k_ratio"].to_numpy(dtype=float)
    p = df["precision"].to_numpy(dtype=float)
    r = df["recall"].to_numpy(dtype=float)
    f = df["fpr"].to_numpy(dtype=float)

    plt.figure(figsize=(7, 4))
    plt.plot(x, p, marker="o", label="Precision (noisy in deleted)")
    plt.plot(x, r, marker="o", label="Recall (noisy coverage)")
    plt.plot(x, f, marker="o", label="FPR (clean deleted / clean total)")
    plt.xscale("log")
    plt.xscale("log")
    plt.xlabel("k ratio (log scale)")
    plt.ylabel("Metric")
    plt.title(f"k-sweep on noisy labels ({tag})")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(os.path.join(out_dir, f"{tag}_k_sweep_pr_rec_fpr.png"), dpi=200, bbox_inches="tight")
    plt.close()


def save_k_sweep(df, out_dir, tag):
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, f"{tag}_k_sweep_metrics.csv"), index=False)

    # 同时输出一个简短 summary
    with open(os.path.join(out_dir, f"{tag}_k_sweep_summary.txt"), "w") as f:
        f.write(df.to_string(index=False))
        f.write("\n")


def rank_score_desc(values):
    """
    输入一维数组，值越大越“异常/不一致”。
    返回 [0,1] 分数，越大越靠前。
    """
    values = np.asarray(values)
    order = np.argsort(values)[::-1]
    ranks = np.empty_like(order, dtype=np.int64)
    ranks[order] = np.arange(len(values))
    if len(values) <= 1:
        return np.ones(len(values), dtype=np.float32)
    return 1.0 - ranks.astype(np.float32) / float(len(values) - 1)


def huber_rho(x, delta=1.5):
    abs_x = np.abs(x)
    quad = np.minimum(abs_x, delta)
    lin = abs_x - quad
    return 0.5 * quad ** 2 + delta * lin


def robust_location_scale(X, eps=1e-6):
    """
    X: [N, D]
    返回 robust center (median) 和 robust scale (MAD-based)
    """
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    scale = 1.4826 * mad + eps
    return med, scale


def extract_penultimate_features(model, loader, desc="feature extraction"):
    """
    通过 model.linear 的输入拿到 penultimate feature.
    这与你当前脚本取 model.linear.weight 梯度是一致的结构假设。
    """
    feature_store = {}
    feats = []
    labels = []
    indices = []

    def hook_fn(module, inputs, output):
        # inputs[0]: [B, D]
        feature_store["feat"] = inputs[0].detach()

    handle = model.linear.register_forward_hook(hook_fn)

    model.eval()
    with torch.no_grad():
        for images, y, idx in tqdm(loader, desc=desc):
            images = images.cuda()
            _ = model(images)
            feat = feature_store["feat"].cpu().numpy()
            feats.append(feat)
            labels.append(y.numpy())
            indices.append(idx.numpy())

    handle.remove()

    feats = np.concatenate(feats, axis=0)
    labels = np.concatenate(labels, axis=0)
    indices = np.concatenate(indices, axis=0)
    return feats, labels, indices


def global_standardize(feats, eps=1e-6):
    mean = feats.mean(axis=0)
    std = feats.std(axis=0) + eps
    feats_std = (feats - mean) / std
    return feats_std, mean, std


def fit_plain_distance_model(feats, labels, num_classes, eps=1e-6):
    """
    为普通距离度量建立一个更原始的 baseline:
    1) 只做全局标准化
    2) 不做通道筛选
    3) 每类中心直接用均值 mean，而不是 robust median
    """
    feats_std, feat_mean, feat_std = global_standardize(feats, eps=eps)

    class_mean = []
    for c in range(num_classes):
        Xc = feats_std[labels == c]
        if len(Xc) == 0:
            class_mean.append(np.zeros(feats_std.shape[1], dtype=np.float32))
        else:
            class_mean.append(Xc.mean(axis=0).astype(np.float32))

    class_mean = np.stack(class_mean, axis=0)  # [C, D]

    plain_model = {
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "class_mean": class_mean,
        "num_classes": num_classes,
    }
    return plain_model


def transform_features_plain(feats, plain_model):
    """
    使用 plain distance baseline 的全维标准化特征。
    """
    Z_plain = (feats - plain_model["feat_mean"]) / plain_model["feat_std"]
    return Z_plain


def compute_l2_inconsistency_plain(Z_plain, obs_labels, plain_model):
    """
    普通 L2 距离 baseline:
    S_L2(z, y) = ||z - mu_y||_2 - min_{c != y} ||z - mu_c||_2
    其中 mu_c 为类均值中心，z 使用全维标准化特征。
    """
    C = plain_model["num_classes"]
    m = Z_plain.shape[0]
    Dmat = np.zeros((m, C), dtype=np.float32)

    for c in range(C):
        center = plain_model["class_mean"][c]
        diff = Z_plain - center[None, :]
        Dmat[:, c] = np.linalg.norm(diff, ord=2, axis=1)

    true_d = Dmat[np.arange(m), obs_labels]
    tmp = Dmat.copy()
    tmp[np.arange(m), obs_labels] = np.inf
    min_other = np.min(tmp, axis=1)
    return true_d - min_other


def compute_l1_inconsistency_plain(Z_plain, obs_labels, plain_model):
    """
    普通 L1 距离 baseline:
    S_L1(z, y) = ||z - mu_y||_1 - min_{c != y} ||z - mu_c||_1
    其中 mu_c 为类均值中心，z 使用全维标准化特征。
    """
    C = plain_model["num_classes"]
    m = Z_plain.shape[0]
    Dmat = np.zeros((m, C), dtype=np.float32)

    for c in range(C):
        center = plain_model["class_mean"][c]
        diff = np.abs(Z_plain - center[None, :])
        Dmat[:, c] = np.sum(diff, axis=1)

    true_d = Dmat[np.arange(m), obs_labels]
    tmp = Dmat.copy()
    tmp[np.arange(m), obs_labels] = np.inf
    min_other = np.min(tmp, axis=1)
    return true_d - min_other


def select_discriminative_channels(feats_std, labels, num_classes, keep_ratio=1.0, eps=1e-6):
    """
    通道判别性筛选：
    R_j = Var_c(mu_cj) / Median_c(scale_cj^2)
    """
    D = feats_std.shape[1]
    if keep_ratio >= 0.999:
        return np.arange(D)

    class_medians = []
    class_scales = []
    for c in range(num_classes):
        Xc = feats_std[labels == c]
        if len(Xc) == 0:
            class_medians.append(np.zeros(D))
            class_scales.append(np.ones(D))
            continue
        med, scale = robust_location_scale(Xc, eps=eps)
        class_medians.append(med)
        class_scales.append(scale)

    class_medians = np.stack(class_medians, axis=0)   # [C, D]
    class_scales = np.stack(class_scales, axis=0)     # [C, D]

    between = np.var(class_medians, axis=0)
    within = np.median(class_scales ** 2, axis=0) + eps
    R = between / within

    keep_dim = max(1, int(round(D * keep_ratio)))
    keep_idx = np.argsort(R)[::-1][:keep_dim]
    keep_idx = np.sort(keep_idx)
    return keep_idx


def fit_representation_model(feats, labels, num_classes, args):
    """
    1) 全局标准化
    2) 通道筛选
    3) 每类 robust center/scale
    4) sklearn 后端按类构建 KNN 模型（CUDA 后端无需构建）
    """
    feats_std, feat_mean, feat_std = global_standardize(feats)
    keep_idx = select_discriminative_channels(
        feats_std, labels, num_classes, keep_ratio=args.channel_keep_ratio
    )
    Z = feats_std[:, keep_idx]

    class_center = []
    class_scale = []
    class_count = []
    for c in range(num_classes):
        Xc = Z[labels == c]
        class_count.append(len(Xc))
        if len(Xc) == 0:
            class_center.append(np.zeros(Z.shape[1], dtype=np.float32))
            class_scale.append(np.ones(Z.shape[1], dtype=np.float32))
        else:
            med, scale = robust_location_scale(Xc)
            class_center.append(med.astype(np.float32))
            class_scale.append(scale.astype(np.float32))

    class_center = np.stack(class_center, axis=0)  # [C, D]
    class_scale = np.stack(class_scale, axis=0)    # [C, D]
    class_count = np.array(class_count, dtype=np.int64)

    # cosine KNN 需要 L2 normalize
    Z_norm = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    knn_models = []
    for c in range(num_classes):
        Xc = Z_norm[labels == c]
        if len(Xc) == 0 or args.knn_backend != 'sklearn':
            knn_models.append(None)
            continue
        n_neighbors = min(len(Xc), args.knn_k + 1)
        nn = NearestNeighbors(
            n_neighbors=n_neighbors,
            metric='cosine',
            algorithm='brute',
            n_jobs=-1
        )
        nn.fit(Xc)
        knn_models.append(nn)

    rep_model = {
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "keep_idx": keep_idx,
        "class_center": class_center,
        "class_scale": class_scale,
        "class_count": class_count,
        "knn_models": knn_models,
        "num_classes": num_classes,
    }
    return rep_model


def transform_features(feats, rep_model):
    feats_std = (feats - rep_model["feat_mean"]) / rep_model["feat_std"]
    Z = feats_std[:, rep_model["keep_idx"]]
    Z_norm = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    return Z, Z_norm


def compute_energy_inconsistency(Z, obs_labels, rep_model, delta=1.5):
    """
    S_E(z, y) = E_y(z) - min_{c != y} E_c(z)
    越大表示越不一致。
    """
    C = rep_model["num_classes"]
    m = Z.shape[0]
    energies = np.zeros((m, C), dtype=np.float32)

    for c in range(C):
        center = rep_model["class_center"][c]
        scale = rep_model["class_scale"][c]
        T = (Z - center[None, :]) / scale[None, :]
        energies[:, c] = huber_rho(T, delta=delta).sum(axis=1)

    true_e = energies[np.arange(m), obs_labels]
    tmp = energies.copy()
    tmp[np.arange(m), obs_labels] = np.inf
    min_other = np.min(tmp, axis=1)
    return true_e - min_other


def compute_knn_inconsistency(Z_norm, obs_labels, rep_model, knn_k=10):
    """
    S_KNN(z, y) = D_y(z) - min_{c != y} D_c(z)
    其中 D_c(z) ~ d * log r_{k,c}(z) + log n_c
    越大表示越不一致。
    """
    C = rep_model["num_classes"]
    d_eff = Z_norm.shape[1]
    m = Z_norm.shape[0]
    Dmat = np.full((m, C), np.inf, dtype=np.float32)

    for c in range(C):
        nn = rep_model["knn_models"][c]
        nc = rep_model["class_count"][c]
        if nn is None or nc == 0:
            continue

        dists, _ = nn.kneighbors(Z_norm, return_distance=True)  # [m, n_neighbors]
        # 所有查询都来自训练集，同类参考集中必然包含查询自身。
        radius_idx = np.full(m, min(knn_k - 1, dists.shape[1] - 1), dtype=np.int64)
        if dists.shape[1] > 1:
            radius_idx[obs_labels == c] = min(knn_k, dists.shape[1] - 1)
        radius = dists[np.arange(m), radius_idx]
        Dmat[:, c] = (
            d_eff * np.log(radius + 1e-12) + np.log(float(nc) + 1.0)
        )

    true_d = Dmat[np.arange(m), obs_labels]
    tmp = Dmat.copy()
    tmp[np.arange(m), obs_labels] = np.inf
    min_other = np.min(tmp, axis=1)
    return true_d - min_other


def compute_knn_inconsistency_cuda(
    Z_norm, obs_labels, rep_model, knn_k=10, query_batch_size=2048
):
    """Exact class-balanced cosine KNN using blockwise CUDA matrix products."""
    if not torch.cuda.is_available():
        raise RuntimeError("--knn_backend cuda requires CUDA")
    if knn_k < 1:
        raise ValueError("--knn_k must be positive")
    if query_batch_size < 1:
        raise ValueError("--knn_query_batch_size must be positive")

    device = torch.device('cuda')
    features = torch.as_tensor(Z_norm, dtype=torch.float32, device=device)
    labels = torch.as_tensor(obs_labels, dtype=torch.long, device=device)
    norms = torch.linalg.vector_norm(features, dim=1, keepdim=True)
    features = features / torch.where(norms > 0, norms, torch.ones_like(norms))

    sample_count, effective_dim = features.shape
    observed_density = torch.empty(sample_count, dtype=torch.float32, device=device)
    best_other_density = torch.full(
        (sample_count,), float('inf'), dtype=torch.float32, device=device
    )

    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for c in tqdm(range(rep_model['num_classes']), desc='Exact CUDA OFA-KNN'):
            class_mask = labels == c
            class_count = int(class_mask.sum().item())
            if class_count == 0:
                continue
            references = features[class_mask]
            neighbor_count = min(class_count, knn_k + 1)
            class_offset = torch.log(
                torch.tensor(float(class_count) + 1.0, dtype=torch.float32, device=device)
            )

            for start in range(0, sample_count, query_batch_size):
                end = min(sample_count, start + query_batch_size)
                distances = features[start:end].matmul(references.t())
                distances.mul_(-1.0).add_(1.0).clamp_(min=0.0, max=2.0)
                nearest = torch.topk(
                    distances, k=neighbor_count, dim=1, largest=False, sorted=True
                ).values

                batch_labels = labels[start:end]
                radius_idx = torch.full(
                    (end - start,),
                    min(knn_k - 1, neighbor_count - 1),
                    dtype=torch.long,
                    device=device,
                )
                same_class = batch_labels == c
                if neighbor_count > 1:
                    radius_idx[same_class] = min(knn_k, neighbor_count - 1)
                radius = nearest.gather(1, radius_idx[:, None]).squeeze(1)
                class_density = (
                    effective_dim * torch.log(radius + 1e-12) + class_offset
                )

                observed_batch = observed_density[start:end]
                observed_batch[same_class] = class_density[same_class]
                other_class = ~same_class
                best_batch = best_other_density[start:end]
                best_batch[other_class] = torch.minimum(
                    best_batch[other_class], class_density[other_class]
                )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32

    return (observed_density - best_other_density).cpu().numpy()


def compute_l2_inconsistency(Z, obs_labels, rep_model):
    """
    普通 L2 距离版本：
    S_L2(z, y) = ||z - mu_y||_2 - min_{c != y} ||z - mu_c||_2
    越大表示越不一致。
    """
    C = rep_model["num_classes"]
    m = Z.shape[0]
    Dmat = np.zeros((m, C), dtype=np.float32)

    for c in range(C):
        center = rep_model["class_center"][c]
        diff = Z - center[None, :]
        Dmat[:, c] = np.linalg.norm(diff, ord=2, axis=1)

    true_d = Dmat[np.arange(m), obs_labels]
    tmp = Dmat.copy()
    tmp[np.arange(m), obs_labels] = np.inf
    min_other = np.min(tmp, axis=1)
    return true_d - min_other


def compute_l1_inconsistency(Z, obs_labels, rep_model):
    """
    普通 L1 距离版本：
    S_L1(z, y) = ||z - mu_y||_1 - min_{c != y} ||z - mu_c||_1
    越大表示越不一致。
    """
    C = rep_model["num_classes"]
    m = Z.shape[0]
    Dmat = np.zeros((m, C), dtype=np.float32)

    for c in range(C):
        center = rep_model["class_center"][c]
        diff = np.abs(Z - center[None, :])
        Dmat[:, c] = np.sum(diff, axis=1)

    true_d = Dmat[np.arange(m), obs_labels]
    tmp = Dmat.copy()
    tmp[np.arange(m), obs_labels] = np.inf
    min_other = np.min(tmp, axis=1)
    return true_d - min_other


def compute_representation_scores_full(feats, obs_labels, rep_model, plain_model, args):
    """
    在全量训练集上直接计算纯特征分数。
    返回:
      energy_score_full: [N]   -> robust class-conditional energy
      knn_score_full:    [N]   -> class-balanced KNN local density
      l2_score_full:     [N]   -> plain L2 distance baseline
      l1_score_full:     [N]   -> plain L1 distance baseline
    """
    # 主方法与稳健对比方法
    Z, Z_norm = transform_features(feats, rep_model)
    energy_score_full = compute_energy_inconsistency(
        Z, obs_labels, rep_model, delta=args.huber_delta
    )
    print(
        f"[OFA-KNN] backend={args.knn_backend}, k={args.knn_k}, "
        f"query_batch_size={args.knn_query_batch_size}"
    )
    if args.knn_backend == 'cuda':
        knn_score_full = compute_knn_inconsistency_cuda(
            Z_norm,
            obs_labels,
            rep_model,
            knn_k=args.knn_k,
            query_batch_size=args.knn_query_batch_size,
        )
    else:
        knn_score_full = compute_knn_inconsistency(
            Z_norm, obs_labels, rep_model, knn_k=args.knn_k
        )

    # 普通距离 baseline：全维标准化 + 类均值中心
    Z_plain = transform_features_plain(feats, plain_model)
    l2_score_full = compute_l2_inconsistency_plain(
        Z_plain, obs_labels, plain_model
    )
    l1_score_full = compute_l1_inconsistency_plain(
        Z_plain, obs_labels, plain_model
    )

    return energy_score_full, knn_score_full, l2_score_full, l1_score_full


def select_topk_indices_from_scores(score_full, target_k):
    """
    直接在全量分数上取 top-k，值越大越可疑。
    """
    target_k = max(1, int(target_k))
    order = np.argsort(score_full)[::-1]
    return order[:target_k].tolist()


def metric_from_selected(selected_idx, noise_or_not):
    """
    noise_or_not=True 表示该样本确实是 noisy.
    """
    selected_idx = np.array(selected_idx, dtype=np.int64)
    noise_or_not = np.asarray(noise_or_not).astype(bool)
    N = len(noise_or_not)
    n_noisy = int(noise_or_not.sum())
    n_clean = N - n_noisy

    if len(selected_idx) == 0:
        return {
            "k": 0,
            "tp": 0,
            "fp": 0,
            "fn": n_noisy,
            "tn": n_clean,
            "precision": 0.0,
            "recall": 0.0,
            "fpr": 0.0,
        }

    tp = int(noise_or_not[selected_idx].sum())
    fp = len(selected_idx) - tp
    fn = n_noisy - tp
    tn = n_clean - fp

    precision = tp / max(len(selected_idx), 1)
    recall = tp / max(n_noisy, 1)
    fpr = fp / max(n_clean, 1)

    return {
        "k": len(selected_idx),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
    }


def retrain_on_trimmed_set(train_dataset, test_loader, del_idxs, num_classes, alpha_plan, args):
    train_dl_trimmed = sample_remove_dataloader(train_dataset, del_idxs)
    
    # seed
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    model = ResNet34(num_classes)
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay=0.0005, momentum=0.9)
    model.cuda()

    train_acc_hist = []
    test_acc_hist = []

    for epoch in range(args.n_epoch):
        adjust_learning_rate(optimizer, epoch, alpha_plan)
        model.train()
        train_acc = train(epoch, train_dl_trimmed, model, optimizer)
        test_acc = evaluate(test_loader=test_loader, model=model)
        train_acc_hist.append(train_acc)
        test_acc_hist.append(test_acc)

    return {
        "best_train_acc": float(np.max(train_acc_hist)),
        "best_test_acc": float(np.max(test_acc_hist)),
        "last_train_acc": float(train_acc_hist[-1]),
        "last_test_acc": float(test_acc_hist[-1]),
    }

def save_dual_gate_report(rows, out_dir, tag):
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"{tag}_oga_vs_dualgate.csv")
    png_path = os.path.join(out_dir, f"{tag}_oga_vs_dualgate.png")

    fieldnames = [
        "k_ratio", "k",
        "oga_precision", "oga_recall", "oga_fpr",
        "dual_precision", "dual_recall", "dual_fpr"
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    x = np.array([r["k_ratio"] for r in rows], dtype=float)

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.plot(x, [r["oga_precision"] for r in rows], marker="o", label="OGA")
    plt.plot(x, [r["dual_precision"] for r in rows], marker="o", label="OGA+Rep")
    plt.xscale("log")
    plt.xlabel("k ratio")
    plt.ylabel("Precision")
    plt.title("Precision vs k")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(1, 3, 2)
    plt.plot(x, [r["oga_recall"] for r in rows], marker="o", label="OGA")
    plt.plot(x, [r["dual_recall"] for r in rows], marker="o", label="OGA+Rep")
    plt.xscale("log")
    plt.xlabel("k ratio")
    plt.ylabel("Recall")
    plt.title("Recall vs k")
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 3)
    plt.plot(x, [r["oga_fpr"] for r in rows], marker="o", label="OGA")
    plt.plot(x, [r["dual_fpr"] for r in rows], marker="o", label="OGA+Rep")
    plt.xscale("log")
    plt.xlabel("k ratio")
    plt.ylabel("FPR")
    plt.title("FPR vs k")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close()

    print(f"[dual-gate report] csv saved to {csv_path}")
    print(f"[dual-gate report] fig saved to {png_path}")


def save_multi_gate_report(rows, out_dir, tag):
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"{tag}_oga_energy_knn_l2_l1_compare.csv")
    png_path = os.path.join(out_dir, f"{tag}_oga_energy_knn_l2_l1_compare.png")

    fieldnames = [
        "k_ratio", "k",
        "oga_precision", "oga_recall", "oga_fpr",
        "energy_precision", "energy_recall", "energy_fpr",
        "knn_precision", "knn_recall", "knn_fpr",
        "l2_precision", "l2_recall", "l2_fpr",
        "l1_precision", "l1_recall", "l1_fpr",
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    x = np.array([r["k_ratio"] for r in rows], dtype=float)

    plt.figure(figsize=(15, 4))

    # precision
    plt.subplot(1, 3, 1)
    plt.plot(x, [r["oga_precision"] for r in rows], marker="o", label="OGA")
    plt.plot(x, [r["energy_precision"] for r in rows], marker="o", label="Feature-Energy")
    plt.plot(x, [r["knn_precision"] for r in rows], marker="o", label="Feature-KNN")
    plt.plot(x, [r["l2_precision"] for r in rows], marker="o", label="Feature-L2")
    plt.plot(x, [r["l1_precision"] for r in rows], marker="o", label="Feature-L1")
    plt.xscale("log")
    plt.xlabel("k ratio")
    plt.ylabel("Precision")
    plt.title("Precision vs k")
    plt.grid(True, alpha=0.3)
    plt.legend()

    # recall
    plt.subplot(1, 3, 2)
    plt.plot(x, [r["oga_recall"] for r in rows], marker="o", label="OGA")
    plt.plot(x, [r["energy_recall"] for r in rows], marker="o", label="Feature-Energy")
    plt.plot(x, [r["knn_recall"] for r in rows], marker="o", label="Feature-KNN")
    plt.plot(x, [r["l2_recall"] for r in rows], marker="o", label="Feature-L2")
    plt.plot(x, [r["l1_recall"] for r in rows], marker="o", label="Feature-L1")
    plt.xscale("log")
    plt.xlabel("k ratio")
    plt.ylabel("Recall")
    plt.title("Recall vs k")
    plt.grid(True, alpha=0.3)

    # fpr
    plt.subplot(1, 3, 3)
    plt.plot(x, [r["oga_fpr"] for r in rows], marker="o", label="OGA")
    plt.plot(x, [r["energy_fpr"] for r in rows], marker="o", label="Feature-Energy")
    plt.plot(x, [r["knn_fpr"] for r in rows], marker="o", label="Feature-KNN")
    plt.plot(x, [r["l2_fpr"] for r in rows], marker="o", label="Feature-L2")
    plt.plot(x, [r["l1_fpr"] for r in rows], marker="o", label="Feature-L1")
    plt.xscale("log")
    plt.xlabel("k ratio")
    plt.ylabel("FPR")
    plt.title("FPR vs k")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close()

    print(f"[multi-gate report] csv saved to {csv_path}")
    print(f"[multi-gate report] fig saved to {png_path}")




#####################################main code ################################################
beginning = time.time()
args = parser.parse_args()
# Seed
random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed(args.seed)

# Hyper Parameters
batch_size = 128
learning_rate = args.lr
noise_type_map = {'clean': 'clean_label', 'worst': 'worse_label', 'aggre': 'aggre_label', 'rand1': 'random_label1',
                  'rand2': 'random_label2', 'rand3': 'random_label3', 'clean100': 'clean_label',
                  'noisy100': 'noisy_label', 'classdep': 'class_dependent', 'real': 'real_world_noisy'}
args.noise_type = noise_type_map[args.noise_type]
# load dataset
complex_datasets = {
    'tiny-imagenet-noise', 'tiny_imagenet_noise', 'tinyimagenet',
    'clothing1m-subset', 'clothing1m_subset', 'clothing1m',
}
if args.dataset in ('tiny-imagenet-noise', 'tiny_imagenet_noise', 'tinyimagenet') and args.noise_type == 'clean_label':
    args.noise_type = 'class_dependent'
if args.dataset in ('clothing1m-subset', 'clothing1m_subset', 'clothing1m') and args.noise_type == 'clean_label':
    args.noise_type = 'real_world_noisy'
if args.noise_path is None:
    if args.dataset == 'cifar10':
        args.noise_path = './data/CIFAR-10_human.pt'
    elif args.dataset == 'cifar100':
        args.noise_path = './data/CIFAR-100_human.pt'
    elif args.dataset in complex_datasets:
        args.noise_path = None
    else:
        raise NameError(f'Undefined dataset {args.dataset}')

train_dataset, test_dataset, num_classes, num_training_samples = input_dataset(args.dataset, args.noise_type,
                                                                               args.noise_path, args.is_human)
noise_prior = train_dataset.noise_prior
noise_or_not = train_dataset.noise_or_not
print('train_labels:', len(train_dataset.train_labels), train_dataset.train_labels[:10])

train_loader = torch.utils.data.DataLoader(dataset=train_dataset,
                                           batch_size=batch_size,
                                           num_workers=args.num_workers,
                                           shuffle=True,
                                           drop_last=False)

test_loader = torch.utils.data.DataLoader(dataset=test_dataset,
                                          batch_size=256,
                                          num_workers=args.num_workers,
                                          shuffle=False)

if args.n_epoch <= 60:
    alpha_plan = [args.lr] * args.n_epoch
else:
    alpha_plan = [args.lr] * 60 + [args.lr * 0.1] * (args.n_epoch - 60)

epoch = 0
train_acc = 0

org_train_acc, new_train_acc = [], []
org_test_acc, new_test_acc = [], []
Info_results = ''

# load model
print('building model...')
# model = ResNet18(num_classes)
model = ResNet34(num_classes)
print('building model done')
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay=0.0005, momentum=0.9)
model.cuda()

# training
noise_prior_cur = noise_prior
for epoch in range(args.n_epoch):
    # train models
    print(f'epoch {epoch}')
    adjust_learning_rate(optimizer, epoch, alpha_plan)
    model.train()
    train_acc = train(epoch, train_loader, model, optimizer)
    # evaluate models
    test_acc = evaluate(test_loader=test_loader, model=model)
    # save results
    print('train acc on train images is ', train_acc)
    print('test acc on test images is ', test_acc)
    org_train_acc.append(train_acc)
    org_test_acc.append(test_acc)

Info_results = "Original Best Accuracy: {}\n".format(np.max(org_test_acc))
# original model on full data has been trained

# ============================================================
# Step 1. Compute per-sample gradient representation (OGA)
# ============================================================
temp_dl = torch.utils.data.DataLoader(
    dataset=train_dataset,
    batch_size=1,
    num_workers=args.num_workers,
    shuffle=False,
    drop_last=False
)

grad_dim = model.linear.weight.numel()
oga_proj_dim = int(os.environ.get("OGA_PROJ_DIM", "512"))
if grad_dim > 10000:
    rng = np.random.RandomState(args.seed)
    oga_projector = (
        rng.normal(0.0, 1.0 / np.sqrt(oga_proj_dim), size=(grad_dim, oga_proj_dim))
        .astype(np.float32)
    )
    grads = np.zeros((len(temp_dl), oga_proj_dim), dtype=np.float32)
    print(f"Using streaming OGA random projection: {grad_dim} -> {oga_proj_dim}")
else:
    oga_projector = None
    grads = np.zeros((len(temp_dl), grad_dim), dtype=np.float32)

for i, (image, label, _) in tqdm(enumerate(temp_dl), total=len(temp_dl), desc="compute sample gradients"):
    image = Variable(image).cuda()
    label = Variable(label).cuda()

    logits = model(image)
    loss = F.cross_entropy(logits, label, reduction='mean')

    first_drv = autograd.grad(loss, model.linear.weight, create_graph=False)[0]
    g = first_drv.detach().flatten()
    g = g / (g.norm(p=2) + 1e-12)
    g_np = g.cpu().numpy().astype(np.float32)
    if oga_projector is not None:
        grads[i] = np.matmul(g_np, oga_projector)
    else:
        grads[i] = g_np

# ============================================================
# Step 2. IForest on gradient space
# ============================================================
start_time = time.time()
if oga_projector is not None:
    clf = IsolationForest(contamination=args.contamination, random_state=args.seed, n_jobs=-1)
    clf.fit(grads)
elif args.dataset == 'cifar10':
    clf = IsolationForest(contamination=args.contamination, random_state=args.seed, n_jobs=-1)
    clf.fit(grads)
else:
    grads_embed = SparseRandomProjection(n_components='auto').fit_transform(grads)
    end_time = time.time()
    # np.save('without-hess/data/grads_resnet.npy', grads)
    # plot_grad(grads_embed, del_idxs, 'without-hess/figs/grads_resnet.png')
    print("\nProjection step completed in {} seconds.\n".format(end_time - start_time))
    grads = grads_embed
    print(grads.shape)
    # compute iforest od on gradient space
    start_time = time.time()
    clf = IsolationForest(contamination=args.contamination, random_state=args.seed, n_jobs=-1)
    clf.fit(grads)

# continuous OGA score: larger => more suspicious
oga_scores = -clf.score_samples(grads)

# binary OGA decision under contamination
oga_pred = clf.predict(grads)  # -1 means outlier
oga_del_idxs = np.where(oga_pred == -1)[0].tolist()

end_time = time.time()
print("\nIForest completed in {} seconds.\n".format(end_time - start_time))
print("\nIForest identified {} outliers.\n".format(len(oga_del_idxs)))

grad_order = np.argsort(oga_scores)[::-1]  # descending suspiciousness

# ============================================================
# Step 3. Pure feature scoring on full training set
# ============================================================
feature_loader = torch.utils.data.DataLoader(
    dataset=train_dataset,
    batch_size=args.feature_batch_size,
    num_workers=args.num_workers,
    shuffle=False,
    drop_last=False
)

feats, obs_labels, feat_indices = extract_penultimate_features(
    model, feature_loader, desc="extract penultimate features"
)

# sanity check: the script relies on dataloader order consistency
assert len(feats) == len(train_dataset)
assert np.all(feat_indices == np.arange(len(train_dataset))), "Feature extraction order mismatch."

rep_model = fit_representation_model(feats, obs_labels, num_classes, args)
plain_model = fit_plain_distance_model(feats, obs_labels, num_classes)

# full-dataset feature scores
energy_score_full, knn_score_full, l2_score_full, l1_score_full = compute_representation_scores_full(
    feats, obs_labels, rep_model, plain_model, args
)

k_ratios = [float(x) for x in args.k_list.split(",") if len(x.strip()) > 0]

# ============================================================
# Step 4. k-sweep: OGA-only vs OGA + representation gate
# ============================================================
is_noisy_setting = (args.noise_type != "clean_label")
tag = f"{args.dataset}_{args.noise_type}_seed{args.seed}"

# ============================================================
# Step 4. k-sweep: OGA vs pure-feature methods
# ============================================================
is_noisy_setting = (args.noise_type != "clean_label")
tag = f"{args.dataset}_{args.noise_type}_seed{args.seed}"

compare_rows = []

if is_noisy_setting:
    for kr in k_ratios:
        target_k = max(1, int(round(len(train_dataset) * kr)))

        # OGA-only
        oga_k = grad_order[:target_k].tolist()
        m_oga = metric_from_selected(oga_k, noise_or_not)

        # Feature-only Energy
        energy_k = select_topk_indices_from_scores(energy_score_full, target_k)
        m_energy = metric_from_selected(energy_k, noise_or_not)

        # Feature-only KNN
        knn_k_idx = select_topk_indices_from_scores(knn_score_full, target_k)
        m_knn = metric_from_selected(knn_k_idx, noise_or_not)

        # Feature-only L2
        l2_k = select_topk_indices_from_scores(l2_score_full, target_k)
        m_l2 = metric_from_selected(l2_k, noise_or_not)

        # Feature-only L1
        l1_k = select_topk_indices_from_scores(l1_score_full, target_k)
        m_l1 = metric_from_selected(l1_k, noise_or_not)

        row = {
            "k_ratio": kr,
            "k": target_k,

            "oga_precision": m_oga["precision"],
            "oga_recall": m_oga["recall"],
            "oga_fpr": m_oga["fpr"],

            "energy_precision": m_energy["precision"],
            "energy_recall": m_energy["recall"],
            "energy_fpr": m_energy["fpr"],

            "knn_precision": m_knn["precision"],
            "knn_recall": m_knn["recall"],
            "knn_fpr": m_knn["fpr"],

            "l2_precision": m_l2["precision"],
            "l2_recall": m_l2["recall"],
            "l2_fpr": m_l2["fpr"],

            "l1_precision": m_l1["precision"],
            "l1_recall": m_l1["recall"],
            "l1_fpr": m_l1["fpr"],
        }
        compare_rows.append(row)

    save_multi_gate_report(compare_rows, args.report_dir, tag)

    print("\n[OGA vs Feature-Energy / Feature-KNN / Feature-L2 / Feature-L1]")
    for r in compare_rows:
        print(r)
else:
    print("\n[multi-gate report] skip noisy evaluation because clean_label has no noise ground truth.\n")

# ============================================================
# Step 5. Final trimming set for retraining
# ============================================================
target_k_final = max(1, int(round(len(train_dataset) * args.contamination)))
trim_method = args.trim_method.lower()

target_k_final = max(1, int(round(len(train_dataset) * args.contamination)))
trim_method = args.trim_method.lower()

if trim_method == "oga":
    del_idxs = grad_order[:target_k_final].tolist()
elif trim_method == "energy":
    del_idxs = select_topk_indices_from_scores(energy_score_full, target_k_final)
elif trim_method == "knn":
    del_idxs = select_topk_indices_from_scores(knn_score_full, target_k_final)
elif trim_method == "l2":
    del_idxs = select_topk_indices_from_scores(l2_score_full, target_k_final)
elif trim_method == "l1":
    del_idxs = select_topk_indices_from_scores(l1_score_full, target_k_final)
else:
    raise ValueError(f"Unknown trim method: {trim_method}")

print(f"\nFinal trimming method = {trim_method}, selected {len(del_idxs)} samples.\n")

# ============================================================
# Step 5. Optional: retrain compare on OGA / Energy / KNN / Fused
# ============================================================
if args.compare_retrain:
    methods = [x.strip().lower() for x in args.retrain_methods.split(",") if len(x.strip()) > 0]
    retrain_rows = []

    for method in methods:
        if method == "oga":
            method_del = grad_order[:target_k_final].tolist()
        elif method == "energy":
            method_del = select_topk_indices_from_scores(energy_score_full, target_k_final)
        elif method == "knn":
            method_del = select_topk_indices_from_scores(knn_score_full, target_k_final)
        elif method == "l2":
            method_del = select_topk_indices_from_scores(l2_score_full, target_k_final)
        elif method == "l1":
            method_del = select_topk_indices_from_scores(l1_score_full, target_k_final)
        else:
            raise ValueError(f"Unknown retrain method: {method}")

        print(f"\n[retrain compare] start retraining with method={method}, removed={len(method_del)}")
        result = retrain_on_trimmed_set(
            train_dataset=train_dataset,
            test_loader=test_loader,
            del_idxs=method_del,
            num_classes=num_classes,
            alpha_plan=alpha_plan,
            args=args
        )

        row = {"method": method, "removed": len(method_del)}
        row.update(result)
        retrain_rows.append(row)

        print(f"[retrain compare] {row}")
        best_test_acc = result["best_test_acc"]
        Info_results = f"{Info_results}{method} retrain best test acc: {best_test_acc}\n"

    if args.save_compare_csv:
        os.makedirs(args.report_dir, exist_ok=True)
        retrain_csv = os.path.join(args.report_dir, f"{tag}_retrain_compare.csv")
        with open(retrain_csv, "w", newline="") as f:
            fieldnames = ["method", "removed", "best_train_acc", "best_test_acc", "last_train_acc", "last_test_acc"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in retrain_rows:
                writer.writerow(r)
        print(f"[retrain compare] csv saved to {retrain_csv}")
else:
    # remove samples from original dataset
    new_train_dl = sample_remove_dataloader(train_dataset, del_idxs)

    # ============================================================
    # Step 6. Retrain model on trimmed dataset
    # ============================================================
    print('building model...')
    model = ResNet34(num_classes)
    print('building model done')
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay=0.0005, momentum=0.9)
    model.cuda()

    for epoch in range(args.n_epoch):
        print(f'epoch {epoch}')
        adjust_learning_rate(optimizer, epoch, alpha_plan)
        model.train()
        train_acc = train(epoch, new_train_dl, model, optimizer)
        test_acc = evaluate(test_loader=test_loader, model=model)
        print('train acc on train images is ', train_acc)
        print('test acc on test images is ', test_acc)
        new_train_acc.append(train_acc)
        new_test_acc.append(test_acc)

    # ============================================================
    # Done
    # ============================================================
    ending = time.time()
    print("\nEntire experiment concluded in {} seconds.\n".format(ending-beginning))
    print("\nOriginal Accuracy: {} || New Accuracy: {}\n".format(np.max(org_test_acc), np.max(new_test_acc)))

    # print(f"org_train_acc: {org_train_acc}")
    # print(f"org_test_acc: {org_test_acc}")
    # print(f"new_train_acc: {new_train_acc}")
    # print(f"new_test_acc: {new_test_acc}")

print(Info_results)
