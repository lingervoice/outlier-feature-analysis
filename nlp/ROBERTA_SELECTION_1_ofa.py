import os
from os.path import exists

from src.dataloader import create_dataloaders
from src.lora_model import LORAEngine, LORAEngine2
from src.influence import IFEngine

import numpy as np
from matplotlib import pyplot as plt
import pickle

from torch.utils.data.sampler import RandomSampler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from typing import Optional, Sized, Iterator
from torch.utils.data import DataLoader

import random
import torch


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


def find_idxs(scores, contamination=0.3):
    del_idxs = np.argpartition(scores, int(contamination * len(scores)))
    del_idxs = del_idxs[:int(contamination * len(scores))]
    return del_idxs


def grads_dict_to_arr(d):
    N = len(d)
    arr = np.zeros((N, 2048))
    for i in range(N):
        arr[i] = d[i]['base_model.model.classifier.modules_to_save.default.out_proj.weight'].numpy().flatten()
    return arr


def sample_remove_dataloader(ds, batch_size, idx_list):
    sampler = RemovalSampler(ds, forbidden=idx_list)
    dl = DataLoader(ds, collate_fn=collate_fn, batch_size=batch_size, sampler=sampler)
    return dl


def retrain_model(dl, task, model_name_or_path="roberta-large", noise_ratio=0.2, batch_size=32,
                  target_modules=["value"], device="cuda", num_epochs=10, lr=3e-4):
    lora_engine2 = LORAEngine2(
        model_name_or_path=model_name_or_path,
        target_modules=target_modules,
        train_dataloader=dl,
        eval_dataloader=eval_dataloader,
        device=device,
        num_epochs=num_epochs,
        lr=lr,
        low_rank=4,
        task=task
    )

    lora_engine2.build_LORA_model()
    history = lora_engine2.train_LORA_model()
    return history


def rank_score_desc(values):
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
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    scale = 1.4826 * mad + eps
    return med, scale


def global_standardize(feats, eps=1e-6):
    mean = feats.mean(axis=0)
    std = feats.std(axis=0) + eps
    return (feats - mean) / std, mean, std


def fit_energy_model(feats, labels, num_classes):
    feats_std, feat_mean, feat_std = global_standardize(feats)
    class_center, class_scale = [], []
    for c in range(num_classes):
        Xc = feats_std[labels == c]
        if len(Xc) == 0:
            class_center.append(np.zeros(feats_std.shape[1], dtype=np.float32))
            class_scale.append(np.ones(feats_std.shape[1], dtype=np.float32))
        else:
            med, scale = robust_location_scale(Xc)
            class_center.append(med.astype(np.float32))
            class_scale.append(scale.astype(np.float32))
    return {
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "class_center": np.stack(class_center, axis=0),
        "class_scale": np.stack(class_scale, axis=0),
        "num_classes": num_classes,
    }


def transform_features(feats, energy_model):
    return (feats - energy_model["feat_mean"]) / energy_model["feat_std"]


def compute_energy_score(feats, labels, energy_model, delta=1.5):
    Z = transform_features(feats, energy_model)
    C = energy_model["num_classes"]
    energies = np.zeros((len(Z), C), dtype=np.float32)

    for c in range(C):
        center = energy_model["class_center"][c]
        scale = energy_model["class_scale"][c]
        T = (Z - center[None, :]) / scale[None, :]
        energies[:, c] = huber_rho(T, delta=delta).sum(axis=1)

    true_e = energies[np.arange(len(Z)), labels]
    tmp = energies.copy()
    tmp[np.arange(len(Z)), labels] = np.inf
    min_other = np.min(tmp, axis=1)
    return true_e - min_other


def fit_knn_models(feats, labels, num_classes, knn_k=10):
    feats_norm = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12)

    models = []
    counts = []
    for c in range(num_classes):
        Xc = feats_norm[labels == c]
        counts.append(len(Xc))
        if len(Xc) == 0:
            models.append(None)
            continue
        nn = NearestNeighbors(
            n_neighbors=min(len(Xc), knn_k + 1),
            metric="cosine",
            algorithm="brute",
            n_jobs=-1
        )
        nn.fit(Xc)
        models.append(nn)

    return {
        "feats_norm": feats_norm,
        "models": models,
        "counts": np.array(counts, dtype=np.int64),
        "num_classes": num_classes,
        "knn_k": knn_k
    }


def compute_knn_score(feats, labels, knn_model):
    feats_norm = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12)
    C = knn_model["num_classes"]
    d_eff = feats.shape[1]
    m = len(feats_norm)

    Dmat = np.full((m, C), np.inf, dtype=np.float32)
    for c in range(C):
        nn = knn_model["models"][c]
        nc = knn_model["counts"][c]
        if nn is None or nc == 0:
            continue

        dists, _ = nn.kneighbors(feats_norm, return_distance=True)
        Dc = np.zeros(m, dtype=np.float32)

        for i in range(m):
            row = dists[i]
            if labels[i] == c and len(row) > 1 and row[0] < 1e-12:
                idx = min(knn_model["knn_k"], len(row) - 1)
                r = row[idx]
            else:
                idx = min(knn_model["knn_k"] - 1, len(row) - 1)
                r = row[idx]
            Dc[i] = d_eff * np.log(r + 1e-12) + np.log(float(nc) + 1.0)

        Dmat[:, c] = Dc

    true_d = Dmat[np.arange(m), labels]
    tmp = Dmat.copy()
    tmp[np.arange(m), labels] = np.inf
    min_other = np.min(tmp, axis=1)
    return true_d - min_other


def fit_plain_distance_model(feats, labels, num_classes, eps=1e-6):
    feats_std, feat_mean, feat_std = global_standardize(feats, eps=eps)

    class_mean = []
    for c in range(num_classes):
        Xc = feats_std[labels == c]
        if len(Xc) == 0:
            class_mean.append(np.zeros(feats_std.shape[1], dtype=np.float32))
        else:
            class_mean.append(Xc.mean(axis=0).astype(np.float32))

    class_mean = np.stack(class_mean, axis=0)

    return {
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "class_mean": class_mean,
        "num_classes": num_classes,
    }


def transform_features_plain(feats, plain_model):
    return (feats - plain_model["feat_mean"]) / plain_model["feat_std"]


def compute_l2_score(feats, labels, plain_model):
    Z = transform_features_plain(feats, plain_model)
    C = plain_model["num_classes"]
    m = Z.shape[0]
    Dmat = np.zeros((m, C), dtype=np.float32)

    for c in range(C):
        center = plain_model["class_mean"][c]
        diff = Z - center[None, :]
        Dmat[:, c] = np.linalg.norm(diff, ord=2, axis=1)

    true_d = Dmat[np.arange(m), labels]
    tmp = Dmat.copy()
    tmp[np.arange(m), labels] = np.inf
    min_other = np.min(tmp, axis=1)
    return true_d - min_other


def compute_l1_score(feats, labels, plain_model):
    Z = transform_features_plain(feats, plain_model)
    C = plain_model["num_classes"]
    m = Z.shape[0]
    Dmat = np.zeros((m, C), dtype=np.float32)

    for c in range(C):
        center = plain_model["class_mean"][c]
        diff = np.abs(Z - center[None, :])
        Dmat[:, c] = np.sum(diff, axis=1)

    true_d = Dmat[np.arange(m), labels]
    tmp = Dmat.copy()
    tmp[np.arange(m), labels] = np.inf
    min_other = np.min(tmp, axis=1)
    return true_d - min_other


def select_topk_indices_from_scores(score_full, target_k):
    target_k = max(1, int(target_k))
    order = np.argsort(score_full)[::-1]
    return order[:target_k]


def extract_llm_features(model, tokenized_datasets, collate_fn, device="cuda"):
    train_loader = DataLoader(
        tokenized_datasets["train"],
        shuffle=False,
        collate_fn=collate_fn,
        batch_size=1
    )

    feature_store = {}
    feats = []
    labels = []

    hook_module = model.base_model.model.classifier.modules_to_save.default.out_proj

    def hook_fn(module, inputs, outputs):
        feature_store["feat"] = inputs[0].detach()

    handle = hook_module.register_forward_hook(hook_fn)

    model.eval()
    with torch.no_grad():
        for batch in train_loader:
            batch.to(device)
            _ = model(**batch)
            feat = feature_store["feat"].detach().cpu().numpy().reshape(-1)
            feats.append(feat)
            labels.append(int(batch["labels"].cpu().numpy()[0]))

    handle.remove()

    feats = np.stack(feats, axis=0)
    labels = np.array(labels, dtype=np.int64)
    return feats, labels


def summarize_histories(name, histories):
    acc_arr = np.array([h["accuracy"] for h in histories], dtype=np.float32)
    f1_arr = np.array([h["f1"] for h in histories], dtype=np.float32)

    best_acc = np.max(acc_arr, axis=1)
    best_f1 = np.max(f1_arr, axis=1)

    print(
        f"{name} | "
        f"best_acc = {best_acc.mean():.6f} ± {best_acc.std():.6f} | "
        f"best_f1 = {best_f1.mean():.6f} ± {best_f1.std():.6f}"
    )


# INITIALIZE PARAMS, TASK AND MODEL
model_name_or_path = "roberta-large"
task = "qnli"  # qnli, sst2, qqp, mrpc
noise_ratio = 0.2
batch_size = 32
target_modules = ["value"]
device = "cuda:1"
num_epochs = 10
lr = 3e-4
DATASET = task

seed = 42
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)

feature_knn_k = 10
feature_huber_delta = 1.5
trim_contamination = 0.3

# CREATE DATALOADERS
dataloader_outputs = create_dataloaders(
    model_name_or_path=model_name_or_path,
    task=task,
    noise_ratio=noise_ratio,
    batch_size=batch_size
)
train_dataloader, eval_dataloader, noise_index, tokenized_datasets, collate_fn = dataloader_outputs

lora_engine = LORAEngine(
    model_name_or_path=model_name_or_path,
    target_modules=target_modules,
    train_dataloader=train_dataloader,
    eval_dataloader=eval_dataloader,
    device=device,
    num_epochs=num_epochs,
    lr=lr,
    low_rank=4,
    task=task
)

# FINETUNE ROBERTA
lora_engine.build_LORA_model()
lora_engine.train_LORA_model()

# OBTAIN GRADIENTS
tr_grad_dict, val_grad_dict = lora_engine.compute_gradient(tokenized_datasets, collate_fn)

# Extract representation features
num_classes = 2
feats, obs_labels = extract_llm_features(
    lora_engine.model,
    tokenized_datasets,
    collate_fn,
    device=device
)

energy_model = fit_energy_model(feats, obs_labels, num_classes=num_classes)
knn_model = fit_knn_models(feats, obs_labels, num_classes=num_classes, knn_k=feature_knn_k)
plain_model = fit_plain_distance_model(feats, obs_labels, num_classes=num_classes)

energy_score_full = compute_energy_score(
    feats, obs_labels, energy_model, delta=feature_huber_delta
)
knn_score_full = compute_knn_score(
    feats, obs_labels, knn_model
)
l2_score_full = compute_l2_score(
    feats, obs_labels, plain_model
)
l1_score_full = compute_l1_score(
    feats, obs_labels, plain_model
)

##############################################
# OBTAIN SELF INFLUENCE BASELINES
grads = grads_dict_to_arr(tr_grad_dict)
grads_dict = {i: {'main': None} for i in range(len(grads))}
for i in range(len(grads)):
    grads_dict[i]['main'] = torch.from_numpy(grads[i].reshape(2, 1024))

self_influences_lissa = []
self_influences_datainf = []

for i in range(len(grads)):
    temp_gr_d = {0: {'main': None}}
    temp_gr_d[0]['main'] = grads_dict[i]['main']

    influence_engine = IFEngine()
    influence_engine.preprocess_gradients(temp_gr_d, temp_gr_d, noise_index)
    influence_engine.compute_hvps(compute_accurate=False)
    influence_engine.compute_IF()

    self_influences_datainf.append(influence_engine.IF_dict['proposed'][0])
    self_influences_lissa.append(influence_engine.IF_dict['LiSSA'][0])

self_influences_datainf = np.array(self_influences_datainf)
self_influences_lissa = np.array(self_influences_lissa)

print(self_influences_datainf.shape, self_influences_lissa.shape)

self_datainf_idxs = find_idxs(self_influences_datainf)
self_lissa_idxs = find_idxs(self_influences_lissa)

##############################################
# OBTAIN ALL OTHER INFLUENCE BASELINES
influence_engine = IFEngine()
influence_engine.preprocess_gradients(tr_grad_dict, tr_grad_dict, noise_index)
influence_engine.compute_hvps(compute_accurate=False)
influence_engine.compute_IF()

iden_idxs = find_idxs(influence_engine.IF_dict['identity'], contamination=trim_contamination)
datainf_idxs = find_idxs(influence_engine.IF_dict['proposed'], contamination=trim_contamination)
lissa_idxs = find_idxs(influence_engine.IF_dict['LiSSA'], contamination=trim_contamination)

# OGA baseline
grads = grads_dict_to_arr(tr_grad_dict)
print(grads.shape)

clf = IsolationForest(contamination=trim_contamination, random_state=seed)
clf.fit(grads)
oga_scores = -clf.score_samples(grads)
target_k = int(trim_contamination * len(oga_scores))
od_idxs = select_topk_indices_from_scores(oga_scores, target_k)

# FEATURE-ONLY trimming sets on FULL training set
energy_idxs = select_topk_indices_from_scores(energy_score_full, target_k)
knn_idxs = select_topk_indices_from_scores(knn_score_full, target_k)
l2_idxs = select_topk_indices_from_scores(l2_score_full, target_k)
l1_idxs = select_topk_indices_from_scores(l1_score_full, target_k)

print(len(od_idxs), len(iden_idxs), len(datainf_idxs), len(lissa_idxs))
print(len(energy_idxs), len(knn_idxs), len(l2_idxs), len(l1_idxs))

# RETRAIN THE MODEL FOR EACH BASELINE AND OUTLIER TRIMMING
results = {
    'outlier': [],
    'feature_energy': [],
    'feature_knn': [],
    'feature_l2': [],
    'feature_l1': [],
    'identity': [],
    'lissa': [],
    'datainf': [],
    'self_lissa': [],
    'self_datainf': []
}

od_trainloader = sample_remove_dataloader(tokenized_datasets['train'], batch_size, od_idxs)
iden_trainloader = sample_remove_dataloader(tokenized_datasets['train'], batch_size, iden_idxs)
datainf_trainloader = sample_remove_dataloader(tokenized_datasets['train'], batch_size, datainf_idxs)
lissa_trainloader = sample_remove_dataloader(tokenized_datasets['train'], batch_size, lissa_idxs)
self_datainf_trainloader = sample_remove_dataloader(tokenized_datasets['train'], batch_size, self_datainf_idxs)
self_lissa_trainloader = sample_remove_dataloader(tokenized_datasets['train'], batch_size, self_lissa_idxs)

energy_trainloader = sample_remove_dataloader(tokenized_datasets['train'], batch_size, energy_idxs)
knn_trainloader = sample_remove_dataloader(tokenized_datasets['train'], batch_size, knn_idxs)
l2_trainloader = sample_remove_dataloader(tokenized_datasets['train'], batch_size, l2_idxs)
l1_trainloader = sample_remove_dataloader(tokenized_datasets['train'], batch_size, l1_idxs)

for _ in range(3):
    results['outlier'].append(retrain_model(od_trainloader, task, device=device))
    results['identity'].append(retrain_model(iden_trainloader, task, device=device))
    results['datainf'].append(retrain_model(datainf_trainloader, task, device=device))
    results['self_datainf'].append(retrain_model(self_datainf_trainloader, task, device=device))
    results['lissa'].append(retrain_model(lissa_trainloader, task, device=device))
    results['self_lissa'].append(retrain_model(self_lissa_trainloader, task, device=device))

    results['feature_energy'].append(retrain_model(energy_trainloader, task, device=device))
    results['feature_knn'].append(retrain_model(knn_trainloader, task, device=device))
    results['feature_l2'].append(retrain_model(l2_trainloader, task, device=device))
    results['feature_l1'].append(retrain_model(l1_trainloader, task, device=device))

print("\n==== Mean best accuracy / f1 over 3 runs ====")
for k, v in results.items():
    summarize_histories(k, v)

os.makedirs('saved_ofa_roberta', exist_ok=True)
with open('saved_ofa_roberta/{}.pkl'.format(DATASET), 'wb') as f:
    pickle.dump(results, f)