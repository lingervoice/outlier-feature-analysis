# -*- coding:utf-8 -*-
import os
import gc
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

from sklearn.ensemble import IsolationForest
from sklearn.manifold import TSNE
from sklearn.random_projection import SparseRandomProjection

import csv


def release_memory(label=None):
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if label is not None:
        print(f"[memory] released temporary objects after {label}")


parser = argparse.ArgumentParser()
parser.add_argument('--contamination', type=float, default=0.05)
parser.add_argument('--lr', type=float, default=0.1)
parser.add_argument('--noise_type', type=str, help='clean, aggre, worst, rand1, rand2, rand3, clean100, noisy100', default='clean')
parser.add_argument('--noise_path', type=str, help='path of CIFAR-10_human.pt', default=None)
parser.add_argument('--dataset', type=str, help=' cifar10 or cifar100', default='cifar10')
parser.add_argument('--n_epoch', type=int, default=50)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--print_freq', type=int, default=50)
parser.add_argument('--num_workers', type=int, default=4, help='how many subprocesses to use for data loading')
parser.add_argument('--is_human', action='store_true', default=False)
parser.add_argument('--grad_batch_size', type=int, default=128,
                    help='batch size for batched final-layer gradient extraction')
parser.add_argument('--influence_proj_dim', type=int, default=512,
                    help='random projection dimension for large final-layer gradients')
parser.add_argument('--influence_project_threshold', type=int, default=10000,
                    help='project final-layer gradients when grad_dim is at least this value')

parser.add_argument('--save_k_sweep', action='store_true', default=True,
                    help='save k-sweep metrics and plots for influence baselines')
parser.add_argument('--k_list', type=str, default="0.002,0.005,0.01,0.02,0.05,0.1",
                    help='comma-separated ratios for k sweep')
parser.add_argument('--report_dir', type=str, default='./ofa_reports_k025',
                    help='directory to save k-sweep reports')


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


def dataloader_perf_kwargs(num_workers):
    kwargs = {"pin_memory": torch.cuda.is_available()}
    if num_workers > 0:
        kwargs.update({"persistent_workers": True, "prefetch_factor": 4})
    return kwargs


def cuda_tensor(x):
    return x.cuda(non_blocking=True)


def extract_features(model, x):
    out = F.relu(model.bn1(model.conv1(x)))
    out = model.layer1(out)
    out = model.layer2(out)
    out = model.layer3(out)
    out = model.layer4(out)
    out = F.adaptive_avg_pool2d(out, 1)
    return out.view(out.size(0), -1)


def compute_influence_scores_from_matrix(grads, lambda_const_param=10, lissa_iterations=10):
    """
    Matrix version of IFEngine for one weight block.
    grads: [N, D] float32, possibly random-projected.
    Returns IF scores where smaller means more suspicious, matching IFEngine.
    """
    G = torch.from_numpy(np.asarray(grads, dtype=np.float32))
    n_train, dim = G.shape
    v = G.mean(dim=0)
    norm2 = torch.sum(G * G, dim=1)
    lambda_const = torch.mean(norm2 / float(dim)) / float(lambda_const_param)
    lambda_const = torch.clamp(lambda_const, min=1e-12)

    identity_if = -(G.mv(v))

    gv = G.mv(v)
    c = gv / (lambda_const + norm2)
    hvp_proposed = (v - G.t().mv(c) / float(n_train)) / lambda_const
    datainf_if = -(G.mv(hvp_proposed))

    running_hvp = v.clone()
    for _ in range(lissa_iterations):
        hvp_tmp = G.t().mv(G.mv(running_hvp)) / float(n_train) - lambda_const * running_hvp
        running_hvp = v + running_hvp - hvp_tmp
    lissa_if = -(G.mv(running_hvp))

    return (
        identity_if.numpy().astype(np.float32, copy=True),
        datainf_if.numpy().astype(np.float32, copy=True),
        lissa_if.numpy().astype(np.float32, copy=True),
    )


def compute_self_influence_scores_from_matrix(grads, lambda_const_param=10, lissa_iterations=10):
    """
    Vectorized self influence for the same one-sample IFEngine computation.
    """
    grads = np.asarray(grads, dtype=np.float32)
    dim = float(grads.shape[1])
    norm2 = np.sum(grads * grads, axis=1, dtype=np.float64)
    lambda_const = np.maximum((norm2 / dim) / float(lambda_const_param), 1e-12)

    self_datainf = -(norm2 / (lambda_const + norm2))

    coeff = np.ones_like(norm2, dtype=np.float64)
    for _ in range(lissa_iterations):
        coeff = 1.0 + coeff - coeff * (norm2 - lambda_const)
    self_lissa = -(coeff * norm2)

    return self_datainf.astype(np.float32), self_lissa.astype(np.float32)


# Train the Model
def train(epoch, train_loader, model, optimizer):
    train_total = 0
    train_correct = 0

    for i, (images, labels, indexes) in enumerate(train_loader):
        batch_size = labels.size(0)

        images = Variable(cuda_tensor(images))
        labels = Variable(cuda_tensor(labels))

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
            print(
                'Epoch [%d/%d], Iter [%d/%d] Training Accuracy: %.4F, Loss: %.4f'
                % (epoch + 1, args.n_epoch, i + 1, len(train_loader.dataset) // batch_size,
                   prec_value, loss.item())
            )

    train_acc = float(train_correct) / float(train_total)
    return train_acc


# Evaluate the Model
def evaluate(test_loader, model):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels, _ in test_loader:
            images = Variable(cuda_tensor(images))
            logits = model(images)
            outputs = F.softmax(logits, dim=1)
            _, pred = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (pred.cpu() == labels).sum()
    acc = 100 * float(correct) / float(total)
    return acc


class RemovalSampler(RandomSampler):
    r"""Sample elements randomly."""
    data_source: Sized
    forbidden: Optional[list]

    def __init__(self, data_source: Sized, forbidden: Optional[list] = []) -> None:
        super().__init__(data_source)
        self.data_source = data_source
        self.forbidden = set(int(x) for x in forbidden)
        self.refill()

    def remove(self, new_forbidden):
        for num in new_forbidden:
            self.forbidden.add(int(num))
        self._remove(new_forbidden)

    def _remove(self, to_remove):
        if len(to_remove) > 0:
            to_remove = set(int(x) for x in to_remove)
            self.idx = [idx for idx in self.idx if idx not in to_remove]
        self._num_samples = len(self.idx)

    def refill(self):
        self.idx = [idx for idx in range(len(self.data_source)) if idx not in self.forbidden]
        self._num_samples = len(self.idx)

    def __iter__(self) -> Iterator[int]:
        idx = self.idx.copy()
        random.shuffle(idx)
        yield from idx


def sample_remove_dataloader(ds, idx_list, bs=128):
    sampler = RemovalSampler(ds, forbidden=idx_list)

    dl = DataLoader(
        dataset=ds,
        batch_size=bs,
        num_workers=args.num_workers,
        shuffle=False,
        drop_last=False,
        sampler=sampler,
        **dataloader_perf_kwargs(args.num_workers)
    )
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
    o_point = Line2D([0], [0], label='Predicted Non-outlier', marker='o', markersize=10,
                     markerfacecolor='tab:purple', markeredgecolor='tab:purple', linestyle='')
    x_point = Line2D([0], [0], label='Predicted Outlier', marker='X', markersize=10,
                     markerfacecolor='tab:purple', markeredgecolor='black', linestyle='')

    plt.legend(bbox_to_anchor=(1.5, 0.5), handles=[o_point, x_point])
    plt.savefig(figname, dpi=300, bbox_inches='tight')


def find_idxs(scores, contamination=0.05):
    del_idxs = np.argpartition(scores, int(contamination * len(scores)))
    del_idxs = del_idxs[:int(contamination * len(scores))]
    return del_idxs


def retrain_and_collect(train_dl_trimmed, num_classes, alpha_plan):
    acc_hist = []

    print('building model...')
    model = ResNet34(num_classes)
    print('building model done')
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay=0.0005, momentum=0.9)
    model.cuda()

    try:
        for epoch in range(args.n_epoch):
            print(f'epoch {epoch}')
            adjust_learning_rate(optimizer, epoch, alpha_plan)
            model.train()
            train_acc = train(epoch, train_dl_trimmed, model, optimizer)
            test_acc = evaluate(test_loader=test_loader, model=model)
            print('train acc on train images is ', train_acc)
            print('test acc on test images is ', test_acc)
            acc_hist.append(test_acc)
    finally:
        del optimizer
        del model
        release_memory("retrain model")

    return acc_hist


def retrain_best_after_removal(name, del_idxs, num_classes, alpha_plan):
    print(f"\n[retrain] method={name}, removed={len(del_idxs)}")
    train_dl_trimmed = sample_remove_dataloader(train_dataset, del_idxs)
    try:
        acc_hist = retrain_and_collect(train_dl_trimmed, num_classes, alpha_plan)
        return float(np.max(acc_hist))
    finally:
        del train_dl_trimmed
        release_memory(f"retrain dataloader {name}")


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


def select_topk_indices_from_scores(score_full, target_k):
    """
    分数越大越可疑，取 top-k.
    """
    target_k = max(1, int(target_k))
    order = np.argsort(score_full)[::-1]
    return order[:target_k].tolist()


def save_influence_k_sweep_report(rows, out_dir, tag):
    os.makedirs(out_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, f"{tag}_influence_k_sweep_compare.csv")
    png_path = os.path.join(out_dir, f"{tag}_influence_k_sweep_compare.png")

    fieldnames = [
        "k_ratio", "k",

        "identity_precision", "identity_recall", "identity_fpr",
        "datainf_precision", "datainf_recall", "datainf_fpr",
        "lissa_precision", "lissa_recall", "lissa_fpr",
        "self_datainf_precision", "self_datainf_recall", "self_datainf_fpr",
        "self_lissa_precision", "self_lissa_recall", "self_lissa_fpr",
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
    plt.plot(x, [r["identity_precision"] for r in rows], marker="o", label="Identity")
    plt.plot(x, [r["datainf_precision"] for r in rows], marker="o", label="DataInf")
    plt.plot(x, [r["lissa_precision"] for r in rows], marker="o", label="LiSSA")
    plt.plot(x, [r["self_datainf_precision"] for r in rows], marker="o", label="Self-DataInf")
    plt.plot(x, [r["self_lissa_precision"] for r in rows], marker="o", label="Self-LiSSA")
    plt.xscale("log")
    plt.xlabel("k ratio")
    plt.ylabel("Precision")
    plt.title("Precision vs k")
    plt.grid(True, alpha=0.3)
    plt.legend()

    # recall
    plt.subplot(1, 3, 2)
    plt.plot(x, [r["identity_recall"] for r in rows], marker="o", label="Identity")
    plt.plot(x, [r["datainf_recall"] for r in rows], marker="o", label="DataInf")
    plt.plot(x, [r["lissa_recall"] for r in rows], marker="o", label="LiSSA")
    plt.plot(x, [r["self_datainf_recall"] for r in rows], marker="o", label="Self-DataInf")
    plt.plot(x, [r["self_lissa_recall"] for r in rows], marker="o", label="Self-LiSSA")
    plt.xscale("log")
    plt.xlabel("k ratio")
    plt.ylabel("Recall")
    plt.title("Recall vs k")
    plt.grid(True, alpha=0.3)

    # fpr
    plt.subplot(1, 3, 3)
    plt.plot(x, [r["identity_fpr"] for r in rows], marker="o", label="Identity")
    plt.plot(x, [r["datainf_fpr"] for r in rows], marker="o", label="DataInf")
    plt.plot(x, [r["lissa_fpr"] for r in rows], marker="o", label="LiSSA")
    plt.plot(x, [r["self_datainf_fpr"] for r in rows], marker="o", label="Self-DataInf")
    plt.plot(x, [r["self_lissa_fpr"] for r in rows], marker="o", label="Self-LiSSA")
    plt.xscale("log")
    plt.xlabel("k ratio")
    plt.ylabel("FPR")
    plt.title("FPR vs k")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close()

    print(f"[influence k-sweep] csv saved to {csv_path}")
    print(f"[influence k-sweep] fig saved to {png_path}")


##################################### main code ################################################
beginning = time.time()
args = parser.parse_args()

# Seed
torch.manual_seed(args.seed)
torch.cuda.manual_seed(args.seed)
torch.backends.cudnn.benchmark = True

# Hyper Parameters
batch_size = 128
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

train_dataset, test_dataset, num_classes, num_training_samples = input_dataset(
    args.dataset, args.noise_type, args.noise_path, args.is_human
)
noise_prior = train_dataset.noise_prior
noise_or_not = train_dataset.noise_or_not
print('train_labels:', len(train_dataset.train_labels), train_dataset.train_labels[:10])

train_loader = torch.utils.data.DataLoader(
    dataset=train_dataset,
    batch_size=128,
    num_workers=args.num_workers,
    shuffle=True,
    drop_last=False,
    **dataloader_perf_kwargs(args.num_workers)
)

test_loader = torch.utils.data.DataLoader(
    dataset=test_dataset,
    batch_size=64,
    num_workers=args.num_workers,
    shuffle=False,
    **dataloader_perf_kwargs(args.num_workers)
)

if args.n_epoch <= 60:
    alpha_plan = [args.lr] * args.n_epoch
else:
    alpha_plan = [args.lr] * 60 + [args.lr * 0.1] * (args.n_epoch - 60)

epoch = 0
train_acc = 0

org_acc = []
new_acc_iden = []
new_acc_datainf = []
new_acc_lissa = []
new_acc_self_datainf = []
new_acc_self_lissa = []

# load model
print('building model...')
model = ResNet34(num_classes)
print('building model done')
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay=0.0005, momentum=0.9)
model.cuda()

# training
noise_prior_cur = noise_prior
for epoch in range(args.n_epoch):
    print(f'epoch {epoch}')
    adjust_learning_rate(optimizer, epoch, alpha_plan)
    model.train()
    train_acc = train(epoch, train_loader, model, optimizer)

    test_acc = evaluate(test_loader=test_loader, model=model)
    print('train acc on train images is ', train_acc)
    print('test acc on test images is ', test_acc)
    org_acc.append(test_acc)

# original model on full data has been trained

# find first-order gradients
temp_dl = torch.utils.data.DataLoader(
    dataset=train_dataset,
    batch_size=args.grad_batch_size,
    num_workers=args.num_workers,
    shuffle=False,
    drop_last=False,
    **dataloader_perf_kwargs(args.num_workers)
)

grad_dim = model.linear.weight.numel()
use_projection = grad_dim >= args.influence_project_threshold
stored_grad_dim = args.influence_proj_dim if use_projection else grad_dim
projector = None
if use_projection:
    if args.influence_proj_dim <= 0:
        raise ValueError("--influence_proj_dim must be positive when projection is enabled")
    projector = SparseRandomProjection(
        n_components=args.influence_proj_dim,
        random_state=args.seed,
    )
    projector.fit(np.zeros((1, grad_dim), dtype=np.float32))
    print(f"Using influence random projection: {grad_dim} -> {args.influence_proj_dim}")

grads = np.zeros((len(train_dataset), stored_grad_dim), dtype=np.float32)
model.eval()
with torch.no_grad():
    for images, labels, indexes in tqdm(temp_dl, total=len(temp_dl), desc="compute final-layer gradients"):
        images = cuda_tensor(images)
        labels = cuda_tensor(labels)
        feats = extract_features(model, images)
        logits = model.linear(feats)
        probs = F.softmax(logits, dim=1)
        probs[torch.arange(labels.size(0), device=labels.device), labels] -= 1.0
        batch_grads = probs.unsqueeze(2) * feats.unsqueeze(1)
        idx_np = indexes.cpu().numpy()
        flat_grads = batch_grads.reshape(labels.size(0), -1).cpu().numpy().astype(np.float32)
        if projector is not None:
            flat_grads = projector.transform(flat_grads).astype(np.float32, copy=False)
        grads[idx_np] = flat_grads

del temp_dl, train_loader, model, optimizer
release_memory("base model and gradient loader")

# ============================================================
# Global influence baselines: identity / DataInf / LiSSA
# ============================================================
identity_if, datainf_if, lissa_if = compute_influence_scores_from_matrix(grads)

print(identity_if.shape)
print(datainf_if.shape)
print(lissa_if.shape)

iden_idxs = find_idxs(identity_if, contamination=args.contamination)
datainf_idxs = find_idxs(datainf_if, contamination=args.contamination)
lissa_idxs = find_idxs(lissa_if, contamination=args.contamination)

release_memory("global influence scores")

# ============================================================
# Self influence baselines: self-DataInf / self-LiSSA
# ============================================================
self_influences_datainf, self_influences_lissa = compute_self_influence_scores_from_matrix(grads)

print(self_influences_datainf.shape)
print(self_influences_lissa.shape)

self_datainf_idxs = find_idxs(self_influences_datainf, contamination=args.contamination)
self_lissa_idxs = find_idxs(self_influences_lissa, contamination=args.contamination)

del grads, projector
release_memory("stored sample gradients after influence scoring")


# ============================================================
# k-sweep for influence baselines
# ============================================================
if args.save_k_sweep and args.noise_type != "clean_label":
    k_ratios = [float(x) for x in args.k_list.split(",") if len(x.strip()) > 0]
    tag = f"{args.dataset}_{args.noise_type}_seed{args.seed}_influence_baselines"

    # 注意：
    # 当前 find_idxs(scores) 取的是最小分数作为删除样本。
    # 因此这里统一取负号，使得 “分数越大越可疑”，与 OFA 的 k-sweep 逻辑一致。
    identity_suspicious_score = -identity_if
    datainf_suspicious_score = -datainf_if
    lissa_suspicious_score = -lissa_if
    self_datainf_suspicious_score = -np.asarray(self_influences_datainf)
    self_lissa_suspicious_score = -np.asarray(self_influences_lissa)

    influence_rows = []

    for kr in k_ratios:
        target_k = max(1, int(round(len(train_dataset) * kr)))

        identity_k = select_topk_indices_from_scores(identity_suspicious_score, target_k)
        datainf_k = select_topk_indices_from_scores(datainf_suspicious_score, target_k)
        lissa_k = select_topk_indices_from_scores(lissa_suspicious_score, target_k)
        self_datainf_k = select_topk_indices_from_scores(self_datainf_suspicious_score, target_k)
        self_lissa_k = select_topk_indices_from_scores(self_lissa_suspicious_score, target_k)

        m_identity = metric_from_selected(identity_k, noise_or_not)
        m_datainf = metric_from_selected(datainf_k, noise_or_not)
        m_lissa = metric_from_selected(lissa_k, noise_or_not)
        m_self_datainf = metric_from_selected(self_datainf_k, noise_or_not)
        m_self_lissa = metric_from_selected(self_lissa_k, noise_or_not)

        row = {
            "k_ratio": kr,
            "k": target_k,

            "identity_precision": m_identity["precision"],
            "identity_recall": m_identity["recall"],
            "identity_fpr": m_identity["fpr"],

            "datainf_precision": m_datainf["precision"],
            "datainf_recall": m_datainf["recall"],
            "datainf_fpr": m_datainf["fpr"],

            "lissa_precision": m_lissa["precision"],
            "lissa_recall": m_lissa["recall"],
            "lissa_fpr": m_lissa["fpr"],

            "self_datainf_precision": m_self_datainf["precision"],
            "self_datainf_recall": m_self_datainf["recall"],
            "self_datainf_fpr": m_self_datainf["fpr"],

            "self_lissa_precision": m_self_lissa["precision"],
            "self_lissa_recall": m_self_lissa["recall"],
            "self_lissa_fpr": m_self_lissa["fpr"],
        }
        influence_rows.append(row)

    save_influence_k_sweep_report(influence_rows, args.report_dir, tag)

    print("\n[Influence k-sweep: Identity / DataInf / LiSSA / Self-DataInf / Self-LiSSA]")
    for r in influence_rows:
        print(r)
else:
    print("\n[influence k-sweep] skip because clean_label has no noise ground truth or save_k_sweep=False.\n")


# Influence computation is finished. Drop large gradient/engine/model objects
# before retraining new models on trimmed datasets.
del identity_if, datainf_if, lissa_if
del self_influences_datainf, self_influences_lissa
for name in [
    "identity_suspicious_score", "datainf_suspicious_score", "lissa_suspicious_score",
    "self_datainf_suspicious_score", "self_lissa_suspicious_score",
    "identity_k", "datainf_k", "lissa_k", "self_datainf_k", "self_lissa_k",
]:
    if name in globals():
        del globals()[name]
release_memory("influence scoring before retrain")

# retrain models on new dataset. Build each trimmed DataLoader only when needed
# so five samplers/loaders are not resident at the same time.
new_acc_iden = retrain_best_after_removal("identity", iden_idxs, num_classes, alpha_plan)
new_acc_datainf = retrain_best_after_removal("datainf", datainf_idxs, num_classes, alpha_plan)
new_acc_lissa = retrain_best_after_removal("lissa", lissa_idxs, num_classes, alpha_plan)
new_acc_self_datainf = retrain_best_after_removal("self_datainf", self_datainf_idxs, num_classes, alpha_plan)
new_acc_self_lissa = retrain_best_after_removal("self_lissa", self_lissa_idxs, num_classes, alpha_plan)

# summarize
org_acc = np.max(org_acc)

ending = time.time()
print("\nEntire experiment concluded in {} seconds.\n".format(ending - beginning))
print(
    "\nOriginal Accuracy: {} || New Accuracy Identity: {} || New Accuracy DataInf: {} || "
    "New Accuracy LiSSA: {} || New Accuracy Self-DataInf: {} || New Accuracy Self-LiSSA: {}\n".format(
        org_acc, new_acc_iden, new_acc_datainf, new_acc_lissa, new_acc_self_datainf, new_acc_self_lissa
    )
)
