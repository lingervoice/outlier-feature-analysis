# -*- coding:utf-8 -*-
"""
OFA direct baseline comparison script.

This script is derived from OFA-experiment.py and adds four directly related
noisy-label / harmful-sample identification baselines:

1) Cleanlab / Confident Learning style score
2) EL2N
3) Prototype-based baseline
4) Deep kNN Label Consistency

Main output:
  - <report_dir>/<tag>_direct_baseline_results.xlsx
      * Scores
      * K_Sweep
      * Score_Time
      * Retrain_Compare, if --compare_retrain is used
  - <report_dir>/<tag>_direct_baseline_precision.png
  - <report_dir>/<tag>_direct_baseline_recall.png
  - <report_dir>/<tag>_direct_baseline_fpr.png

Optional individual CSV files can be enabled by --save_individual_csv.

Optional retraining:
  --compare_retrain --retrain_methods cleanlab,el2n,prototype,deep_knn
"""

import os
import csv
import time
import random
import argparse
import zipfile
import html
from typing import Optional, Sized, Iterator, Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
from torch.autograd import Variable
from torch.utils.data import DataLoader
from torch.utils.data.sampler import RandomSampler
from tqdm import tqdm

from sklearn.neighbors import NearestNeighbors
from sklearn.random_projection import SparseRandomProjection
from sklearn.ensemble import IsolationForest

from data.datasets import input_dataset
from models import *


# ============================================================
# Arguments
# ============================================================
parser = argparse.ArgumentParser()
parser.add_argument('--contamination', type=float, default=0.025,
                    help='final trimming ratio used for optional retraining')
parser.add_argument('--lr', type=float, default=0.01)
parser.add_argument('--noise_type', type=str,
                    help='clean, aggre, worst, rand1, rand2, rand3, clean100, noisy100',
                    default='clean')
parser.add_argument('--noise_path', type=str, help='path of CIFAR-10_human.pt / CIFAR-100_human.pt', default=None)
parser.add_argument('--dataset', type=str, help='cifar10 or cifar100', default='cifar10')
parser.add_argument('--n_epoch', type=int, default=50)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--print_freq', type=int, default=50)
parser.add_argument('--num_workers', type=int, default=4)
parser.add_argument('--is_human', action='store_true', default=False)
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--test_batch_size', type=int, default=256)
parser.add_argument('--feature_batch_size', type=int, default=128)

# Baseline-specific parameters
parser.add_argument('--methods', type=str,
                    default='cleanlab,el2n,prototype,deep_knn',
                    help='comma-separated methods. choices: cleanlab,el2n,prototype,deep_knn,ofa_knn,oga')
parser.add_argument('--include_ofa_knn', action='store_true', default=False,
                    help='also report OFA-KNN as the main method reference')
parser.add_argument('--include_oga', action='store_true', default=False,
                    help='also report OGA as an existing baseline reference')
parser.add_argument('--k_list', type=str, default='0.002,0.005,0.01,0.02,0.05,0.1',
                    help='comma-separated selection ratios for noisy-label identification evaluation')
parser.add_argument('--report_dir', type=str, default='./ofa_direct_baseline_reports',
                    help='directory for xlsx, optional csv, and figures')
parser.add_argument('--results_xlsx', type=str, default='',
                    help='optional explicit path for the consolidated xlsx workbook. '
                         'Default: <report_dir>/<tag>_direct_baseline_results.xlsx')
parser.add_argument('--save_individual_csv', action='store_true', default=False,
                    help='also save the old separate csv files for each result table')

parser.add_argument('--cleanlab_score_method', type=str, default='normalized_margin',
                    help='cleanlab ranking method if cleanlab is installed: self_confidence, normalized_margin, confidence_weighted_entropy')
parser.add_argument('--el2n_epochs', type=int, default=10,
                    help='number of early epochs used for EL2N accumulation')
parser.add_argument('--deep_knn_k', type=int, default=50,
                    help='k for global deep kNN label consistency')
parser.add_argument('--knn_k', type=int, default=10,
                    help='k for class-conditional OFA-KNN when --include_ofa_knn is used')
parser.add_argument('--channel_keep_ratio', type=float, default=1.0,
                    help='channel keep ratio for OFA-KNN reference')

# Optional retraining after trimming
parser.add_argument('--compare_retrain', action='store_true', default=False,
                    help='retrain one model for each selected method after removing top contamination samples')
parser.add_argument('--retrain_methods', type=str,
                    default='cleanlab,el2n,prototype,deep_knn',
                    help='comma-separated methods to retrain')
parser.add_argument('--save_compare_csv', action='store_true', default=True)


# Global variables used by train/retrain helpers, kept for compatibility with the original script style.
args = None
train_dataset = None
learning_rate = None


# ============================================================
# Basic training / evaluation utilities
# ============================================================
def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def adjust_learning_rate(optimizer, epoch, alpha_plan):
    for param_group in optimizer.param_groups:
        param_group['lr'] = alpha_plan[epoch]


def accuracy(logit, target, topk=(1,)):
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


def init_training_dynamics(num_samples: int) -> Dict[str, np.ndarray]:
    return {
        'el2n_sum': np.zeros(num_samples, dtype=np.float64),
        'el2n_count': np.zeros(num_samples, dtype=np.int64),
    }


def update_training_dynamics(dynamics: Dict[str, np.ndarray], epoch: int,
                             logits: torch.Tensor, labels: torch.Tensor, indexes: torch.Tensor,
                             args):
    """
    EL2N: || softmax(logits) - onehot(y) ||_2, averaged over early epochs.
    Larger EL2N means more suspicious.
    """
    with torch.no_grad():
        if epoch >= args.el2n_epochs:
            return

        idx_np = indexes.detach().cpu().numpy().astype(np.int64)
        labels_dev = labels.detach()
        logits_det = logits.detach()
        probs = F.softmax(logits_det, dim=1)
        onehot = torch.zeros_like(probs)
        onehot.scatter_(1, labels_dev.view(-1, 1), 1.0)
        el2n = torch.norm(probs - onehot, p=2, dim=1).detach().cpu().numpy()
        dynamics['el2n_sum'][idx_np] += el2n
        dynamics['el2n_count'][idx_np] += 1


def train_one_epoch(epoch, train_loader, model, optimizer, dynamics=None, args=None):
    train_total = 0
    train_correct = 0

    for i, (images, labels, indexes) in enumerate(train_loader):
        batch_size = labels.size(0)
        images = Variable(images).cuda()
        labels = Variable(labels).cuda()

        logits = model(images)
        prec, _ = accuracy(logits, labels, topk=(1, 5))
        prec_value = float(prec.item())
        train_total += 1
        train_correct += prec_value
        loss = F.cross_entropy(logits, labels, reduction='mean')

        if dynamics is not None:
            update_training_dynamics(dynamics, epoch, logits, labels, indexes, args)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (i + 1) % args.print_freq == 0:
            print('Epoch [%d/%d], Iter [%d/%d] Training Accuracy: %.4F, Loss: %.4f'
                  % (epoch + 1, args.n_epoch, i + 1, len(train_loader.dataset) // batch_size, prec_value, loss.item()))

    train_acc = float(train_correct) / float(train_total)
    return train_acc


def evaluate(test_loader, model):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels, _ in test_loader:
            images = Variable(images).cuda()
            logits = model(images)
            outputs = F.softmax(logits, dim=1)
            _, pred = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (pred.cpu() == labels).sum()
    return 100 * float(correct) / float(total)


class RemovalSampler(RandomSampler):
    data_source: Sized
    forbidden: Optional[list]

    def __init__(self, data_source: Sized, forbidden: Optional[list] = None) -> None:
        super().__init__(data_source)
        self.data_source = data_source
        self.forbidden = [] if forbidden is None else list(forbidden)
        self.refill()

    def remove(self, new_forbidden):
        for num in new_forbidden:
            if num not in self.forbidden:
                self.forbidden.append(num)
        self._remove(new_forbidden)

    def _remove(self, to_remove):
        for num in to_remove:
            if num in self.idx:
                self.idx.remove(num)
        self._num_samples = len(self.idx)

    def refill(self):
        self.idx = list(range(len(self.data_source)))
        self._remove(self.forbidden)

    def __iter__(self) -> Iterator[int]:
        for _ in range(self.num_samples // 32):
            batch = random.sample(self.idx, 32)
            self._remove(batch)
            yield from batch
        if self.num_samples % 32 > 0:
            yield from random.sample(self.idx, self.num_samples % 32)
        self.refill()


def sample_remove_dataloader(ds, idx_list, bs=128):
    sampler = RemovalSampler(ds, forbidden=idx_list)
    return DataLoader(dataset=ds,
                      batch_size=bs,
                      num_workers=args.num_workers,
                      shuffle=False,
                      drop_last=False,
                      sampler=sampler)


# ============================================================
# Feature / probability collection
# ============================================================
def collect_train_outputs_and_features(model, loader, desc='collect train outputs/features'):
    """
    Collect final model probabilities, logits, penultimate features, observed labels, and dataset indices.
    The penultimate feature is obtained from the input of model.linear, consistent with the OFA script.
    """
    feature_store = {}
    feats, logits_all, probs_all, labels_all, indices_all = [], [], [], [], []

    def hook_fn(module, inputs, output):
        feature_store['feat'] = inputs[0].detach()

    handle = model.linear.register_forward_hook(hook_fn)

    model.eval()
    with torch.no_grad():
        for images, y, idx in tqdm(loader, desc=desc):
            images = images.cuda()
            logits = model(images)
            probs = F.softmax(logits, dim=1)
            feat = feature_store['feat']

            feats.append(feat.detach().cpu().numpy())
            logits_all.append(logits.detach().cpu().numpy())
            probs_all.append(probs.detach().cpu().numpy())
            labels_all.append(y.numpy())
            indices_all.append(idx.numpy())

    handle.remove()

    feats = np.concatenate(feats, axis=0)
    logits_all = np.concatenate(logits_all, axis=0)
    probs_all = np.concatenate(probs_all, axis=0)
    labels_all = np.concatenate(labels_all, axis=0).astype(np.int64)
    indices_all = np.concatenate(indices_all, axis=0).astype(np.int64)

    order = np.argsort(indices_all)
    feats = feats[order]
    logits_all = logits_all[order]
    probs_all = probs_all[order]
    labels_all = labels_all[order]
    indices_all = indices_all[order]

    assert np.all(indices_all == np.arange(len(indices_all))), 'Dataloader index order mismatch after sorting.'
    return feats, logits_all, probs_all, labels_all, indices_all


def global_standardize(feats, eps=1e-6):
    mean = feats.mean(axis=0)
    std = feats.std(axis=0) + eps
    return (feats - mean) / std, mean, std


def l2_normalize_np(x, eps=1e-12):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + eps)


# ============================================================
# Direct baseline scoring functions
# ============================================================
def compute_cleanlab_confident_learning_scores(probs: np.ndarray, obs_labels: np.ndarray,
                                               method: str = 'normalized_margin') -> np.ndarray:
    """
    Cleanlab / Confident Learning style ranking.

    If cleanlab is installed, use cleanlab.rank.get_label_quality_scores.
    Otherwise, use a deterministic fallback equivalent to normalized-margin suspiciousness:
        score = max_{c != y} p(c|x) - p(y|x)
    Larger score means more suspicious.

    Note: for strict Confident Learning, pred_probs should preferably be out-of-sample
    probabilities. This script uses the trained model's training-set probabilities for
    consistency with the existing OFA/OGA execution style. If you need strict CL,
    replace probs by K-fold out-of-sample predictions.
    """
    obs_labels = np.asarray(obs_labels).astype(np.int64)
    n = len(obs_labels)

    try:
        from cleanlab.rank import get_label_quality_scores
        quality = get_label_quality_scores(labels=obs_labels, pred_probs=probs, method=method)
        score = 1.0 - np.asarray(quality, dtype=np.float64)
        return score.astype(np.float32)
    except Exception as e:
        print(f'[Cleanlab fallback] cleanlab unavailable or failed ({repr(e)}). Use normalized-margin fallback.')
        self_conf = probs[np.arange(n), obs_labels]
        tmp = probs.copy()
        tmp[np.arange(n), obs_labels] = -np.inf
        max_other = np.max(tmp, axis=1)
        return (max_other - self_conf).astype(np.float32)



def compute_el2n_scores(dynamics: Dict[str, np.ndarray]) -> np.ndarray:
    count = np.maximum(dynamics['el2n_count'], 1)
    return (dynamics['el2n_sum'] / count).astype(np.float32)


def compute_prototype_based_scores(feats: np.ndarray, obs_labels: np.ndarray, num_classes: int) -> np.ndarray:
    """
    Prototype-based baseline.
    Use standardized and L2-normalized penultimate features. Each class prototype is the
    normalized mean of features annotated as that class. Score is cosine distance to the
    annotated-class prototype:
        S(x_i) = 1 - cos(z_i, prototype_{y_i})
    Larger score means the sample is farther from its noisy-label class prototype.
    """
    Z, _, _ = global_standardize(feats)
    Z = l2_normalize_np(Z)

    dim = Z.shape[1]
    prototypes = np.zeros((num_classes, dim), dtype=np.float32)
    for c in range(num_classes):
        Xc = Z[obs_labels == c]
        if len(Xc) == 0:
            continue
        proto = Xc.mean(axis=0, keepdims=True)
        proto = l2_normalize_np(proto)[0]
        prototypes[c] = proto.astype(np.float32)

    sim = np.sum(Z * prototypes[obs_labels], axis=1)
    score = 1.0 - sim
    return score.astype(np.float32)


def compute_deep_knn_label_consistency_scores(feats: np.ndarray, obs_labels: np.ndarray, k: int = 50) -> np.ndarray:
    """
    Deep kNN Label Consistency baseline.
    Build a global kNN graph in the deep feature space and score a sample by neighbor-label disagreement:
        S(x_i) = 1 - (# neighbors with same observed label / k)
    Larger score means stronger local label inconsistency.
    """
    Z, _, _ = global_standardize(feats)
    Z = l2_normalize_np(Z)
    n = len(Z)
    n_neighbors = min(n, k + 1)

    nn = NearestNeighbors(n_neighbors=n_neighbors, metric='cosine', algorithm='brute', n_jobs=-1)
    nn.fit(Z)
    _, neigh_idx = nn.kneighbors(Z, return_distance=True)

    scores = np.zeros(n, dtype=np.float32)
    for i in range(n):
        row = neigh_idx[i]
        # Remove self if present. Then keep at most k neighbors.
        row = row[row != i]
        if len(row) == 0:
            scores[i] = 0.0
            continue
        row = row[:k]
        same_ratio = float(np.mean(obs_labels[row] == obs_labels[i]))
        scores[i] = 1.0 - same_ratio
    return scores


# ============================================================
# Optional references: OGA and OFA-KNN
# ============================================================
def compute_oga_scores(model, train_dataset, args):
    temp_dl = DataLoader(dataset=train_dataset,
                         batch_size=1,
                         num_workers=args.num_workers,
                         shuffle=False,
                         drop_last=False)
    grad_dim = model.linear.weight.numel()
    oga_proj_dim = int(os.environ.get('OGA_PROJ_DIM', '512'))
    if grad_dim > 10000:
        rng = np.random.RandomState(args.seed)
        oga_projector = (
            rng.normal(0.0, 1.0 / np.sqrt(oga_proj_dim), size=(grad_dim, oga_proj_dim))
            .astype(np.float32)
        )
        grads = np.zeros((len(temp_dl), oga_proj_dim), dtype=np.float32)
        print(f'Using streaming OGA random projection: {grad_dim} -> {oga_proj_dim}')
    else:
        oga_projector = None
        grads = np.zeros((len(temp_dl), grad_dim), dtype=np.float32)

    model.eval()
    for i, (image, label, _) in tqdm(enumerate(temp_dl), total=len(temp_dl), desc='compute OGA gradients'):
        image = Variable(image).cuda()
        label = Variable(label).cuda()
        logits = model(image)
        loss = F.cross_entropy(logits, label, reduction='mean')
        first_drv = torch.autograd.grad(loss, model.linear.weight, create_graph=False)[0]
        g = first_drv.detach().flatten()
        g = g / (g.norm(p=2) + 1e-12)
        g_np = g.cpu().numpy().astype(np.float32)
        if oga_projector is not None:
            grads[i] = np.matmul(g_np, oga_projector)
        else:
            grads[i] = g_np

    if grad_dim > 10000 and oga_projector is None:
        grads = SparseRandomProjection(n_components='auto').fit_transform(grads)

    clf = IsolationForest(contamination=args.contamination, random_state=args.seed, n_jobs=-1)
    clf.fit(grads)
    return (-clf.score_samples(grads)).astype(np.float32)


def select_discriminative_channels(feats_std, labels, num_classes, keep_ratio=1.0, eps=1e-6):
    D = feats_std.shape[1]
    if keep_ratio >= 0.999:
        return np.arange(D)

    class_medians, class_scales = [], []
    for c in range(num_classes):
        Xc = feats_std[labels == c]
        if len(Xc) == 0:
            class_medians.append(np.zeros(D))
            class_scales.append(np.ones(D))
        else:
            med = np.median(Xc, axis=0)
            mad = np.median(np.abs(Xc - med), axis=0)
            class_medians.append(med)
            class_scales.append(1.4826 * mad + eps)

    class_medians = np.stack(class_medians, axis=0)
    class_scales = np.stack(class_scales, axis=0)
    between = np.var(class_medians, axis=0)
    within = np.median(class_scales ** 2, axis=0) + eps
    ratio = between / within
    keep_dim = max(1, int(round(D * keep_ratio)))
    keep_idx = np.argsort(ratio)[::-1][:keep_dim]
    return np.sort(keep_idx)


def fit_ofa_knn_model(feats, labels, num_classes, args):
    feats_std, feat_mean, feat_std = global_standardize(feats)
    keep_idx = select_discriminative_channels(feats_std, labels, num_classes, args.channel_keep_ratio)
    Z = feats_std[:, keep_idx]
    Z_norm = l2_normalize_np(Z)

    knn_models = []
    class_count = []
    for c in range(num_classes):
        Xc = Z_norm[labels == c]
        class_count.append(len(Xc))
        if len(Xc) == 0:
            knn_models.append(None)
            continue
        n_neighbors = min(len(Xc), args.knn_k + 1)
        nn = NearestNeighbors(n_neighbors=n_neighbors, metric='cosine', algorithm='brute', n_jobs=-1)
        nn.fit(Xc)
        knn_models.append(nn)

    return {
        'feat_mean': feat_mean,
        'feat_std': feat_std,
        'keep_idx': keep_idx,
        'knn_models': knn_models,
        'class_count': np.asarray(class_count, dtype=np.int64),
        'num_classes': num_classes,
    }


def compute_ofa_knn_scores(feats, obs_labels, ofa_model, knn_k=10):
    feats_std = (feats - ofa_model['feat_mean']) / ofa_model['feat_std']
    Z = feats_std[:, ofa_model['keep_idx']]
    Z_norm = l2_normalize_np(Z)

    C = ofa_model['num_classes']
    d_eff = Z_norm.shape[1]
    n = len(Z_norm)
    Dmat = np.full((n, C), np.inf, dtype=np.float32)

    for c in range(C):
        nn = ofa_model['knn_models'][c]
        nc = ofa_model['class_count'][c]
        if nn is None or nc == 0:
            continue
        dists, _ = nn.kneighbors(Z_norm, return_distance=True)
        Dc = np.zeros(n, dtype=np.float32)
        for i in range(n):
            row = dists[i]
            if obs_labels[i] == c and len(row) > 1 and row[0] < 1e-12:
                idx = min(knn_k, len(row) - 1)
            else:
                idx = min(knn_k - 1, len(row) - 1)
            r = row[idx]
            Dc[i] = d_eff * np.log(r + 1e-12) + np.log(float(nc) + 1.0)
        Dmat[:, c] = Dc

    true_d = Dmat[np.arange(n), obs_labels]
    tmp = Dmat.copy()
    tmp[np.arange(n), obs_labels] = np.inf
    min_other = np.min(tmp, axis=1)
    return (true_d - min_other).astype(np.float32)


# ============================================================
# Metrics / reports / retraining
# ============================================================
def parse_method_list(method_str: str) -> List[str]:
    return [m.strip().lower() for m in method_str.split(',') if len(m.strip()) > 0]


def select_topk_indices_from_scores(score_full, target_k):
    target_k = max(1, int(target_k))
    order = np.argsort(score_full)[::-1]
    return order[:target_k].tolist()


def metric_from_selected(selected_idx, noise_or_not):
    selected_idx = np.asarray(selected_idx, dtype=np.int64)
    noise_or_not = np.asarray(noise_or_not).astype(bool)
    N = len(noise_or_not)
    n_noisy = int(noise_or_not.sum())
    n_clean = N - n_noisy
    tp = int(noise_or_not[selected_idx].sum()) if len(selected_idx) > 0 else 0
    fp = int(len(selected_idx) - tp)
    fn = n_noisy - tp
    tn = n_clean - fp
    precision = tp / max(len(selected_idx), 1)
    recall = tp / max(n_noisy, 1)
    fpr = fp / max(n_clean, 1)
    return {
        'k': int(len(selected_idx)),
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'tn': tn,
        'precision': precision,
        'recall': recall,
        'fpr': fpr,
    }


def save_score_table(score_dict: Dict[str, np.ndarray], labels: np.ndarray, noise_or_not: np.ndarray,
                     out_dir: str, tag: str, save_csv: bool = False) -> pd.DataFrame:
    """
    Build the per-sample score table. By default, the table is returned for the
    consolidated workbook. Set save_csv=True to additionally write the legacy CSV.
    """
    os.makedirs(out_dir, exist_ok=True)
    rows = {
        'index': np.arange(len(labels)),
        'observed_label': labels,
        'is_noisy': np.asarray(noise_or_not).astype(bool),
    }
    for method, score in score_dict.items():
        rows[f'{method}_score'] = score
    df = pd.DataFrame(rows)

    if save_csv:
        csv_path = os.path.join(out_dir, f'{tag}_direct_baseline_scores.csv')
        df.to_csv(csv_path, index=False)
        print(f'[score table] csv saved to {csv_path}')
    return df


# ============================================================
# Minimal XLSX writer using only the Python standard library.
# This avoids requiring openpyxl/xlsxwriter in the experiment environment.
# ============================================================
def _safe_sheet_name(name: str, used_names: set) -> str:
    invalid = ['\\', '/', '*', '[', ']', ':', '?']
    safe = ''.join('_' if ch in invalid else ch for ch in str(name)).strip()
    safe = safe[:31] if safe else 'Sheet'
    base = safe
    i = 1
    while safe in used_names:
        suffix = f'_{i}'
        safe = (base[:31 - len(suffix)] + suffix) if len(base) + len(suffix) > 31 else base + suffix
        i += 1
    used_names.add(safe)
    return safe


def _excel_col_name(col_idx: int) -> str:
    """1-indexed column number to Excel column name."""
    name = ''
    while col_idx > 0:
        col_idx, rem = divmod(col_idx - 1, 26)
        name = chr(65 + rem) + name
    return name


def _cell_xml(row_idx: int, col_idx: int, value) -> str:
    ref = f'{_excel_col_name(col_idx)}{row_idx}'
    if pd.isna(value):
        return f'<c r="{ref}"/>'
    if isinstance(value, (bool, np.bool_)):
        return f'<c r="{ref}" t="b"><v>{1 if bool(value) else 0}</v></c>'
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        v = float(value)
        if np.isfinite(v):
            if isinstance(value, (int, np.integer)):
                text = str(int(value))
            else:
                text = repr(v)
            return f'<c r="{ref}"><v>{text}</v></c>'
    text = html.escape(str(value), quote=False)
    return f'<c r="{ref}" t="inlineStr"><is><t>{text}</t></is></c>'


def _worksheet_xml(df: pd.DataFrame) -> str:
    df = df.copy()
    headers = list(df.columns)
    n_rows = len(df) + 1
    n_cols = max(1, len(headers))
    dim = f'A1:{_excel_col_name(n_cols)}{max(1, n_rows)}'

    rows_xml = []
    header_cells = ''.join(_cell_xml(1, j + 1, h) for j, h in enumerate(headers))
    rows_xml.append(f'<row r="1">{header_cells}</row>')

    for i, row in enumerate(df.itertuples(index=False, name=None), start=2):
        cells = ''.join(_cell_xml(i, j + 1, value) for j, value in enumerate(row))
        rows_xml.append(f'<row r="{i}">{cells}</row>')

    cols_xml = ''.join(
        f'<col min="{i}" max="{i}" width="{min(max(len(str(headers[i-1])) + 2, 12), 32)}" customWidth="1"/>'
        for i in range(1, n_cols + 1)
    )

    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
           xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <dimension ref="{dim}"/>
  <sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>
  <cols>{cols_xml}</cols>
  <sheetData>{''.join(rows_xml)}</sheetData>
  <autoFilter ref="{dim}"/>
</worksheet>'''


def save_consolidated_xlsx(sheet_tables: Dict[str, pd.DataFrame], xlsx_path: str):
    """
    Save all result tables into one Excel workbook, with each table as one worksheet.
    This intentionally writes a real .xlsx file rather than CSV, because CSV has no worksheet concept.
    """
    xlsx_dir = os.path.dirname(os.path.abspath(xlsx_path))
    os.makedirs(xlsx_dir, exist_ok=True)
    used_names = set()
    sheets = [(_safe_sheet_name(name, used_names), df.reset_index(drop=True))
              for name, df in sheet_tables.items() if df is not None]

    if not sheets:
        print('[xlsx] skipped because no tables were provided.')
        return

    content_types = ['''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>''']
    for i, _ in enumerate(sheets, start=1):
        content_types.append(f'  <Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>')
    content_types.append('</Types>')

    workbook_sheets = []
    workbook_rels = ['''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">''']
    for i, (sheet_name, _) in enumerate(sheets, start=1):
        workbook_sheets.append(f'<sheet name="{html.escape(sheet_name, quote=True)}" sheetId="{i}" r:id="rId{i}"/>')
        workbook_rels.append(f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>')
    workbook_rels.append(f'<Relationship Id="rId{len(sheets)+1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>')
    workbook_rels.append('</Relationships>')

    workbook_xml = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
          xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>{''.join(workbook_sheets)}</sheets>
</workbook>'''

    root_rels = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>'''

    styles_xml = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts>
  <fills count="1"><fill><patternFill patternType="none"/></fill></fills>
  <borders count="1"><border/></borders>
  <cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
  <cellXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/></cellXfs>
  <cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>
</styleSheet>'''

    with zipfile.ZipFile(xlsx_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr('[Content_Types].xml', '\\n'.join(content_types))
        zf.writestr('_rels/.rels', root_rels)
        zf.writestr('xl/workbook.xml', workbook_xml)
        zf.writestr('xl/_rels/workbook.xml.rels', '\\n'.join(workbook_rels))
        zf.writestr('xl/styles.xml', styles_xml)
        for i, (_, df) in enumerate(sheets, start=1):
            zf.writestr(f'xl/worksheets/sheet{i}.xml', _worksheet_xml(df))

    print(f'[xlsx] consolidated workbook saved to {xlsx_path}')


def save_k_sweep_report(score_dict: Dict[str, np.ndarray], noise_or_not: np.ndarray,
                        k_ratios: List[float], out_dir: str, tag: str, save_csv: bool = False) -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    N = len(noise_or_not)

    for method, score in score_dict.items():
        order = np.argsort(score)[::-1]
        for kr in k_ratios:
            target_k = max(1, int(round(N * kr)))
            selected = order[:target_k]
            m = metric_from_selected(selected, noise_or_not)
            row = {
                'method': method,
                'k_ratio': kr,
                'k': target_k,
                'tp': m['tp'],
                'fp': m['fp'],
                'fn': m['fn'],
                'tn': m['tn'],
                'precision': m['precision'],
                'recall': m['recall'],
                'fpr': m['fpr'],
            }
            rows.append(row)

    df = pd.DataFrame(rows)
    if save_csv:
        csv_path = os.path.join(out_dir, f'{tag}_direct_baseline_k_sweep.csv')
        df.to_csv(csv_path, index=False)
        print(f'[k-sweep] csv saved to {csv_path}')

    # Print compact summary at contamination ratio if present, otherwise all rows.
    print('\n[Direct baseline k-sweep summary]')
    print(df.to_string(index=False))

    plot_metric_curves(df, out_dir, tag)
    return df


def plot_metric_curves(df: pd.DataFrame, out_dir: str, tag: str):
    os.makedirs(out_dir, exist_ok=True)
    for metric in ['precision', 'recall', 'fpr']:
        plt.figure(figsize=(7, 4))
        for method in df['method'].unique():
            sub = df[df['method'] == method].sort_values('k_ratio')
            plt.plot(sub['k_ratio'].to_numpy(dtype=float),
                     sub[metric].to_numpy(dtype=float),
                     marker='o', label=method)
        plt.xscale('log')
        plt.xlabel('k ratio')
        plt.ylabel(metric)
        plt.title(f'{metric} vs k ratio ({tag})')
        plt.grid(True, alpha=0.3)
        plt.legend()
        png_path = os.path.join(out_dir, f'{tag}_direct_baseline_{metric}.png')
        plt.savefig(png_path, dpi=220, bbox_inches='tight')
        plt.close()
        print(f'[plot] saved to {png_path}')


def retrain_on_trimmed_set(train_dataset, test_loader, del_idxs, num_classes, alpha_plan, args):
    train_dl_trimmed = sample_remove_dataloader(train_dataset, del_idxs, bs=args.batch_size)

    set_all_seeds(args.seed)
    model = ResNet34(num_classes)
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay=0.0005, momentum=0.9)
    model.cuda()

    train_acc_hist, test_acc_hist = [], []
    for epoch in range(args.n_epoch):
        adjust_learning_rate(optimizer, epoch, alpha_plan)
        model.train()
        train_acc = train_one_epoch(epoch, train_dl_trimmed, model, optimizer, dynamics=None, args=args)
        test_acc = evaluate(test_loader=test_loader, model=model)
        train_acc_hist.append(train_acc)
        test_acc_hist.append(test_acc)
        print(f'[retrain] epoch={epoch} train_acc={train_acc:.4f} test_acc={test_acc:.4f}')

    return {
        'best_train_acc': float(np.max(train_acc_hist)),
        'best_test_acc': float(np.max(test_acc_hist)),
        'last_train_acc': float(train_acc_hist[-1]),
        'last_test_acc': float(test_acc_hist[-1]),
    }


def build_retrain_dataframe(rows: List[dict], out_dir: str, tag: str, save_csv: bool = False) -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    fieldnames = ['method', 'removed', 'best_train_acc', 'best_test_acc', 'last_train_acc', 'last_test_acc']
    df = pd.DataFrame(rows, columns=fieldnames)
    if save_csv:
        csv_path = os.path.join(out_dir, f'{tag}_direct_baseline_retrain_compare.csv')
        df.to_csv(csv_path, index=False)
        print(f'[retrain compare] csv saved to {csv_path}')
    return df


# ============================================================
# Main
# ============================================================
def main():
    global args, train_dataset, learning_rate

    beginning = time.time()
    args = parser.parse_args()
    set_all_seeds(args.seed)

    batch_size = args.batch_size
    learning_rate = args.lr

    noise_type_map = {
        'clean': 'clean_label',
        'worst': 'worse_label',
        'aggre': 'aggre_label',
        'rand1': 'random_label1',
        'rand2': 'random_label2',
        'rand3': 'random_label3',
        'clean100': 'clean_label',
        'noisy100': 'noisy_label',
        'classdep': 'class_dependent',
        'real': 'real_world_noisy',
    }
    args.noise_type = noise_type_map[args.noise_type]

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

    train_dataset, test_dataset, num_classes, num_training_samples = input_dataset(
        args.dataset, args.noise_type, args.noise_path, args.is_human
    )
    noise_or_not = np.asarray(train_dataset.noise_or_not).astype(bool)
    print('train_labels:', len(train_dataset.train_labels), train_dataset.train_labels[:10])
    print(f'num_classes={num_classes}, num_training_samples={num_training_samples}, noisy_count={int(noise_or_not.sum())}')

    train_loader = DataLoader(dataset=train_dataset,
                              batch_size=batch_size,
                              num_workers=args.num_workers,
                              shuffle=True,
                              drop_last=False)
    test_loader = DataLoader(dataset=test_dataset,
                             batch_size=args.test_batch_size,
                             num_workers=args.num_workers,
                             shuffle=False)

    if args.n_epoch <= 60:
        alpha_plan = [args.lr] * args.n_epoch
    else:
        alpha_plan = [args.lr] * 60 + [args.lr * 0.1] * (args.n_epoch - 60)

    # ------------------------------------------------------------
    # 1. Train base model and collect training dynamics for EL2N.
    # ------------------------------------------------------------
    print('building base model...')
    model = ResNet34(num_classes)
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay=0.0005, momentum=0.9)
    model.cuda()

    dynamics = init_training_dynamics(len(train_dataset))
    org_train_acc, org_test_acc = [], []

    for epoch in range(args.n_epoch):
        print(f'epoch {epoch}')
        adjust_learning_rate(optimizer, epoch, alpha_plan)
        model.train()
        train_acc = train_one_epoch(epoch, train_loader, model, optimizer, dynamics=dynamics, args=args)
        test_acc = evaluate(test_loader=test_loader, model=model)
        org_train_acc.append(train_acc)
        org_test_acc.append(test_acc)
        print('train acc on train images is ', train_acc)
        print('test acc on test images is ', test_acc)

    original_best_acc = float(np.max(org_test_acc))
    print(f'Original Best Accuracy: {original_best_acc:.4f}')

    # ------------------------------------------------------------
    # 2. Collect final probabilities and penultimate representations.
    # ------------------------------------------------------------
    feature_loader = DataLoader(dataset=train_dataset,
                                batch_size=args.feature_batch_size,
                                num_workers=args.num_workers,
                                shuffle=False,
                                drop_last=False)
    feats, logits_all, probs_all, obs_labels, feat_indices = collect_train_outputs_and_features(
        model, feature_loader, desc='collect probabilities and penultimate features'
    )
    assert len(feats) == len(train_dataset)

    # ------------------------------------------------------------
    # 3. Compute selected baseline scores.
    # ------------------------------------------------------------
    methods = parse_method_list(args.methods)
    if args.include_ofa_knn and 'ofa_knn' not in methods:
        methods.append('ofa_knn')
    if args.include_oga and 'oga' not in methods:
        methods.append('oga')

    valid_methods = {'cleanlab', 'el2n', 'prototype', 'deep_knn', 'ofa_knn', 'oga'}
    invalid = [m for m in methods if m not in valid_methods]
    if invalid:
        raise ValueError(f'Unknown methods: {invalid}. Valid choices: {sorted(valid_methods)}')

    score_dict = {}
    score_time_rows = []

    for method in methods:
        print(f'\n[score] computing method={method}')
        t0 = time.time()
        if method == 'cleanlab':
            score = compute_cleanlab_confident_learning_scores(
                probs_all, obs_labels, method=args.cleanlab_score_method
            )
        elif method == 'el2n':
            score = compute_el2n_scores(dynamics)
        elif method == 'prototype':
            score = compute_prototype_based_scores(feats, obs_labels, num_classes)
        elif method == 'deep_knn':
            score = compute_deep_knn_label_consistency_scores(feats, obs_labels, k=args.deep_knn_k)
        elif method == 'ofa_knn':
            ofa_model = fit_ofa_knn_model(feats, obs_labels, num_classes, args)
            score = compute_ofa_knn_scores(feats, obs_labels, ofa_model, knn_k=args.knn_k)
        elif method == 'oga':
            score = compute_oga_scores(model, train_dataset, args)
        else:
            raise ValueError(method)
        elapsed = time.time() - t0
        score_dict[method] = np.asarray(score, dtype=np.float32)
        score_time_rows.append({'method': method, 'score_time_s': elapsed})
        print(f'[score] method={method}, time={elapsed:.2f}s, score range=({float(np.min(score)):.6f}, {float(np.max(score)):.6f})')

    # ------------------------------------------------------------
    # 4. Save scores and k-sweep identification metrics.
    # ------------------------------------------------------------
    k_ratios = [float(x) for x in args.k_list.split(',') if len(x.strip()) > 0]
    tag = f'{args.dataset}_{args.noise_type}_seed{args.seed}'

    result_tables = {}

    score_df = save_score_table(
        score_dict, obs_labels, noise_or_not, args.report_dir, tag,
        save_csv=args.save_individual_csv
    )
    result_tables['Scores'] = score_df

    if args.noise_type != 'clean_label':
        k_sweep_df = save_k_sweep_report(
            score_dict, noise_or_not, k_ratios, args.report_dir, tag,
            save_csv=args.save_individual_csv
        )
        result_tables['K_Sweep'] = k_sweep_df
    else:
        print('[k-sweep] skipped because clean_label has no noisy-label ground truth.')

    score_time_df = pd.DataFrame(score_time_rows)
    result_tables['Score_Time'] = score_time_df
    if args.save_individual_csv:
        score_time_csv = os.path.join(args.report_dir, f'{tag}_direct_baseline_score_time.csv')
        score_time_df.to_csv(score_time_csv, index=False)
        print(f'[score time] csv saved to {score_time_csv}')

    # ------------------------------------------------------------
    # 5. Optional retraining comparison after removing top-k suspicious samples.
    # ------------------------------------------------------------
    retrain_rows = []
    if args.compare_retrain:
        target_k_final = max(1, int(round(len(train_dataset) * args.contamination)))
        retrain_methods = parse_method_list(args.retrain_methods)

        for method in retrain_methods:
            if method not in score_dict:
                raise ValueError(f'Method {method} not in score_dict. Add it to --methods or use include flags first.')
            del_idxs = select_topk_indices_from_scores(score_dict[method], target_k_final)
            print(f'\n[retrain compare] method={method}, removed={len(del_idxs)}')
            result = retrain_on_trimmed_set(
                train_dataset=train_dataset,
                test_loader=test_loader,
                del_idxs=del_idxs,
                num_classes=num_classes,
                alpha_plan=alpha_plan,
                args=args,
            )
            row = {'method': method, 'removed': len(del_idxs)}
            row.update(result)
            retrain_rows.append(row)
            print(f'[retrain compare] {row}')

        retrain_df = build_retrain_dataframe(
            retrain_rows, args.report_dir, tag,
            save_csv=(args.save_compare_csv and args.save_individual_csv)
        )
        result_tables['Retrain_Compare'] = retrain_df

    results_xlsx = args.results_xlsx.strip()
    if not results_xlsx:
        results_xlsx = os.path.join(args.report_dir, f'{tag}_C{args.contamination}_direct_baseline_results.xlsx')
    save_consolidated_xlsx(result_tables, results_xlsx)

    ending = time.time()
    print('\nEntire direct-baseline experiment concluded in {:.2f} seconds.'.format(ending - beginning))
    print('Original Best Accuracy: {:.4f}'.format(original_best_acc))


if __name__ == '__main__':
    main()
