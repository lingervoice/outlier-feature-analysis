# -*- coding:utf-8 -*-
import os
# import torch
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

from sklearn.ensemble import IsolationForest
from sklearn.manifold import TSNE
from sklearn.random_projection import SparseRandomProjection

from datainf_influence_functions import IFEngine

import csv

parser = argparse.ArgumentParser()
parser.add_argument('--contamination', type=float, default=0.025)
parser.add_argument('--lr', type=float, default=0.1)
parser.add_argument('--noise_type', type=str, help='clean, aggre, worst, rand1, rand2, rand3, clean100, noisy100', default='clean')
parser.add_argument('--noise_path', type=str, help='path of CIFAR-10_human.pt', default=None)
parser.add_argument('--dataset', type=str, help=' cifar10 or cifar100', default='cifar10')
parser.add_argument('--n_epoch', type=int, default=100)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--print_freq', type=int, default=50)
parser.add_argument('--num_workers', type=int, default=4, help='how many subprocesses to use for data loading')
parser.add_argument('--is_human', action='store_true', default=False)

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


# Train the Model
def train(epoch, train_loader, model, optimizer):
    train_total = 0
    train_correct = 0

    for i, (images, labels, indexes) in enumerate(train_loader):
        ind = indexes.cpu().numpy().transpose()
        batch_size = len(ind)

        images = Variable(images).cuda()
        labels = Variable(labels).cuda()

        logits = model(images)

        prec, _ = accuracy(logits, labels, topk=(1, 5))
        train_total += 1
        train_correct += prec
        loss = F.cross_entropy(logits, labels, reduce=True)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (i + 1) % args.print_freq == 0:
            print(
                'Epoch [%d/%d], Iter [%d/%d] Training Accuracy: %.4F, Loss: %.4f'
                % (epoch + 1, args.n_epoch, i + 1, len(train_dataset) // batch_size, prec, loss.data)
            )

    train_acc = float(train_correct) / float(train_total)
    return train_acc


# Evaluate the Model
def evaluate(test_loader, model):
    model.eval()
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
    r"""Sample elements randomly."""
    data_source: Sized
    forbidden: Optional[list]

    def __init__(self, data_source: Sized, forbidden: Optional[list] = []) -> None:
        super().__init__(data_source)
        self.data_source = data_source
        self.forbidden = forbidden
        self.refill()

    def remove(self, new_forbidden):
        for num in new_forbidden:
            if not (num in self.forbidden):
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
        yield from random.sample(self.idx, self.num_samples % 32)
        self.refill()


def sample_remove_dataloader(ds, idx_list, bs=128):
    sampler = RemovalSampler(ds, forbidden=idx_list)

    dl = DataLoader(
        dataset=train_dataset,
        batch_size=bs,
        num_workers=args.num_workers,
        shuffle=False,
        drop_last=False,
        sampler=sampler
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


def build_grads_dict(grads, num_classes):
    grads_dict = {i: {'main': None} for i in range(len(grads))}
    for i in range(len(grads)):
        if num_classes == 10:
            grads_dict[i]['main'] = torch.from_numpy(grads[i].reshape(10, 512))
        else:
            grads_dict[i]['main'] = torch.from_numpy(grads[i].reshape(100, 512))
    return grads_dict


def retrain_and_collect(train_dl_trimmed, num_classes, alpha_plan):
    acc_hist = []

    print('building model...')
    model = ResNet34(num_classes)
    print('building model done')
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay=0.0005, momentum=0.9)
    model.cuda()

    for epoch in range(args.n_epoch):
        print(f'epoch {epoch}')
        adjust_learning_rate(optimizer, epoch, alpha_plan)
        model.train()
        train_acc = train(epoch, train_dl_trimmed, model, optimizer)
        test_acc = evaluate(test_loader=test_loader, model=model)
        print('train acc on train images is ', train_acc)
        print('test acc on test images is ', test_acc)
        acc_hist.append(test_acc)

    return acc_hist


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
    'noisy100': 'noisy_label'
}
args.noise_type = noise_type_map[args.noise_type]

# load dataset
if args.noise_path is None:
    if args.dataset == 'cifar10':
        args.noise_path = './data/CIFAR-10_human.pt'
    elif args.dataset == 'cifar100':
        args.noise_path = './data/CIFAR-100_human.pt'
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
    shuffle=False,
    drop_last=False
)

test_loader = torch.utils.data.DataLoader(
    dataset=test_dataset,
    batch_size=64,
    num_workers=args.num_workers,
    shuffle=False
)

alpha_plan = [0.1] * 60 + [0.01] * 40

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
    batch_size=1,
    num_workers=args.num_workers,
    shuffle=False,
    drop_last=False
)

if args.dataset == 'cifar10':
    grads = np.zeros((len(temp_dl), 5120))
else:
    grads = np.zeros((len(temp_dl), 51200))

for i, (image, label, _) in tqdm(enumerate(temp_dl), total=len(temp_dl)):
    image = Variable(image).cuda()
    label = Variable(label).cuda()

    logits = model(image)
    loss = F.cross_entropy(logits, label, reduce=True)

    first_drv = autograd.grad(loss, model.linear.weight, create_graph=True)[0]
    grads[i] = first_drv.cpu().detach().numpy().flatten()

# obtain dict of gradients
grads_dict = build_grads_dict(grads, num_classes)

# ============================================================
# Global influence baselines: identity / DataInf / LiSSA
# ============================================================
inf_eng = IFEngine()
inf_eng.preprocess_gradients(grads_dict, grads_dict)
inf_eng.compute_hvps(compute_accurate=False)
inf_eng.compute_IF()

print(inf_eng.IF_dict['identity'].shape)
print(inf_eng.IF_dict['proposed'].shape)
print(inf_eng.IF_dict['LiSSA'].shape)

iden_idxs = find_idxs(inf_eng.IF_dict['identity'], contamination=args.contamination)
datainf_idxs = find_idxs(inf_eng.IF_dict['proposed'], contamination=args.contamination)
lissa_idxs = find_idxs(inf_eng.IF_dict['LiSSA'], contamination=args.contamination)

# ============================================================
# Self influence baselines: self-DataInf / self-LiSSA
# ============================================================
self_influences_datainf = []
self_influences_lissa = []

for i in tqdm(range(len(grads)), desc="compute self influence"):
    temp_gr_d = {0: {'main': grads_dict[i]['main']}}

    self_eng = IFEngine()
    self_eng.preprocess_gradients(temp_gr_d, temp_gr_d)
    self_eng.compute_hvps(compute_accurate=False)
    self_eng.compute_IF()

    self_influences_datainf.append(self_eng.IF_dict['proposed'][0])
    self_influences_lissa.append(self_eng.IF_dict['LiSSA'][0])

self_influences_datainf = np.array(self_influences_datainf)
self_influences_lissa = np.array(self_influences_lissa)

print(self_influences_datainf.shape)
print(self_influences_lissa.shape)

self_datainf_idxs = find_idxs(self_influences_datainf, contamination=args.contamination)
self_lissa_idxs = find_idxs(self_influences_lissa, contamination=args.contamination)


# ============================================================
# k-sweep for influence baselines
# ============================================================
if args.save_k_sweep and args.noise_type != "clean_label":
    k_ratios = [float(x) for x in args.k_list.split(",") if len(x.strip()) > 0]
    tag = f"{args.dataset}_{args.noise_type}_seed{args.seed}_influence_baselines"

    # 注意：
    # 当前 find_idxs(scores) 取的是最小分数作为删除样本。
    # 因此这里统一取负号，使得 “分数越大越可疑”，与 OFA 的 k-sweep 逻辑一致。
    identity_suspicious_score = -np.asarray(inf_eng.IF_dict['identity'])
    datainf_suspicious_score = -np.asarray(inf_eng.IF_dict['proposed'])
    lissa_suspicious_score = -np.asarray(inf_eng.IF_dict['LiSSA'])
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


# remove samples from original dataset
train_dl_iden = sample_remove_dataloader(train_dataset, iden_idxs)
train_dl_datainf = sample_remove_dataloader(train_dataset, datainf_idxs)
train_dl_lissa = sample_remove_dataloader(train_dataset, lissa_idxs)
train_dl_self_datainf = sample_remove_dataloader(train_dataset, self_datainf_idxs)
train_dl_self_lissa = sample_remove_dataloader(train_dataset, self_lissa_idxs)

# retrain models on new dataset
new_acc_iden = retrain_and_collect(train_dl_iden, num_classes, alpha_plan)
new_acc_datainf = retrain_and_collect(train_dl_datainf, num_classes, alpha_plan)
new_acc_lissa = retrain_and_collect(train_dl_lissa, num_classes, alpha_plan)
new_acc_self_datainf = retrain_and_collect(train_dl_self_datainf, num_classes, alpha_plan)
new_acc_self_lissa = retrain_and_collect(train_dl_self_lissa, num_classes, alpha_plan)

# summarize
org_acc = np.max(org_acc)
new_acc_iden = np.max(new_acc_iden)
new_acc_datainf = np.max(new_acc_datainf)
new_acc_lissa = np.max(new_acc_lissa)
new_acc_self_datainf = np.max(new_acc_self_datainf)
new_acc_self_lissa = np.max(new_acc_self_lissa)

ending = time.time()
print("\nEntire experiment concluded in {} seconds.\n".format(ending - beginning))
print(
    "\nOriginal Accuracy: {} || New Accuracy Identity: {} || New Accuracy DataInf: {} || "
    "New Accuracy LiSSA: {} || New Accuracy Self-DataInf: {} || New Accuracy Self-LiSSA: {}\n".format(
        org_acc, new_acc_iden, new_acc_datainf, new_acc_lissa, new_acc_self_datainf, new_acc_self_lissa
    )
)