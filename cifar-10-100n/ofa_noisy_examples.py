# -*- coding:utf-8 -*-
"""Run OFA on CIFAR-N and visualize true-positive noisy samples only."""

import argparse
import os
import pickle
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.datasets import input_dataset
from models import ResNet34


NOISE_TYPE_MAP = {
    "aggre": "aggre_label",
    "worst": "worse_label",
    "rand1": "random_label1",
    "rand2": "random_label2",
    "rand3": "random_label3",
    "noisy100": "noisy_label",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train OFA once and export true-positive noisy CIFAR-N examples."
    )
    parser.add_argument("--dataset", choices=("cifar10", "cifar100"), default="cifar10")
    parser.add_argument("--noise_type", choices=tuple(NOISE_TYPE_MAP), default="aggre")
    parser.add_argument("--noise_path", type=str, default=None)
    parser.add_argument("--contamination", type=float, default=0.05)
    parser.add_argument("--n_epoch", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--feature_batch_size", type=int, default=128)
    parser.add_argument("--trim_method", choices=("energy", "knn", "l2", "l1"), default="knn",
                        help="OFA representation score used to select harmful samples")
    parser.add_argument("--knn_k", type=int, default=10)
    parser.add_argument("--huber_delta", type=float, default=1.5)
    parser.add_argument("--channel_keep_ratio", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--print_freq", type=int, default=50)
    parser.add_argument("--num_examples", type=int, default=10)
    parser.add_argument("--output", type=str, default="",
                        help="output PNG path; defaults to ./ofa_noisy_examples/<tag>.png")
    parser.add_argument("--dpi", type=int, default=250)
    return parser.parse_args()


def validate_args(args):
    if not 0.0 < args.contamination < 0.5:
        raise ValueError("--contamination must be between 0 and 0.5")
    if args.n_epoch < 1:
        raise ValueError("--n_epoch must be positive")
    if args.num_examples < 1:
        raise ValueError("--num_examples must be positive")
    if args.dataset == "cifar100" and args.noise_type != "noisy100":
        raise ValueError("CIFAR-100N requires --noise_type noisy100")
    if args.dataset == "cifar10" and args.noise_type == "noisy100":
        raise ValueError("CIFAR-10N requires aggre, worst, rand1, rand2, or rand3")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def loader_kwargs(args):
    kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "worker_init_fn": seed_worker,
    }
    if args.num_workers > 0:
        kwargs.update({"persistent_workers": True, "prefetch_factor": 4})
    return kwargs


def build_learning_rate_plan(lr, n_epoch):
    if n_epoch <= 60:
        return [lr] * n_epoch
    return [lr] * 60 + [lr * 0.1] * (n_epoch - 60)


def train_model(model, train_loader, args, device):
    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr, momentum=0.9, weight_decay=0.0005
    )
    lr_plan = build_learning_rate_plan(args.lr, args.n_epoch)

    for epoch in range(args.n_epoch):
        for group in optimizer.param_groups:
            group["lr"] = lr_plan[epoch]

        model.train()
        loss_sum = 0.0
        sample_count = 0
        for step, (images, labels, _) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            loss = F.cross_entropy(logits, labels, reduction="mean")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            loss_sum += float(loss.item()) * batch_size
            sample_count += batch_size
            if step % args.print_freq == 0:
                print(
                    f"Epoch [{epoch + 1}/{args.n_epoch}] "
                    f"Iter [{step}/{len(train_loader)}] Loss: {loss.item():.4f}"
                )

        print(f"Epoch [{epoch + 1}/{args.n_epoch}] mean loss: {loss_sum / sample_count:.4f}")


def extract_penultimate_features(model, dataset, args, device):
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.feature_batch_size,
        shuffle=False,
        drop_last=False,
        generator=generator,
        **loader_kwargs(args),
    )

    feature_store = {}
    features = []
    labels = []
    indices = []

    def hook_fn(module, inputs, output):
        feature_store["feat"] = inputs[0].detach()

    model.eval()
    handle = model.linear.register_forward_hook(hook_fn)
    try:
        with torch.no_grad():
            for images, observed_labels, batch_indices in tqdm(loader, desc="Extract OFA features"):
                images = images.to(device, non_blocking=True)
                _ = model(images)
                features.append(feature_store["feat"].cpu().numpy())
                labels.append(observed_labels.numpy())
                indices.append(batch_indices.numpy())
    finally:
        handle.remove()

    return (
        np.concatenate(features, axis=0),
        np.concatenate(labels, axis=0),
        np.concatenate(indices, axis=0),
    )


def huber_rho(x, delta=1.5):
    abs_x = np.abs(x)
    quad = np.minimum(abs_x, delta)
    lin = abs_x - quad
    return 0.5 * quad ** 2 + delta * lin


def robust_location_scale(X, eps=1e-6):
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    return med, 1.4826 * mad + eps


def global_standardize(feats, eps=1e-6):
    mean = feats.mean(axis=0)
    std = feats.std(axis=0) + eps
    return (feats - mean) / std, mean, std


def fit_plain_distance_model(feats, labels, num_classes, eps=1e-6):
    feats_std, feat_mean, feat_std = global_standardize(feats, eps=eps)
    class_mean = []
    for c in range(num_classes):
        Xc = feats_std[labels == c]
        if len(Xc) == 0:
            class_mean.append(np.zeros(feats_std.shape[1], dtype=np.float32))
        else:
            class_mean.append(Xc.mean(axis=0).astype(np.float32))
    return {
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "class_mean": np.stack(class_mean, axis=0),
        "num_classes": num_classes,
    }


def transform_features_plain(feats, plain_model):
    return (feats - plain_model["feat_mean"]) / plain_model["feat_std"]


def compute_l2_inconsistency_plain(Z_plain, obs_labels, plain_model):
    num_classes = plain_model["num_classes"]
    sample_count = Z_plain.shape[0]
    distances = np.zeros((sample_count, num_classes), dtype=np.float32)
    for c in range(num_classes):
        diff = Z_plain - plain_model["class_mean"][c][None, :]
        distances[:, c] = np.linalg.norm(diff, ord=2, axis=1)
    observed_distance = distances[np.arange(sample_count), obs_labels]
    distances[np.arange(sample_count), obs_labels] = np.inf
    return observed_distance - np.min(distances, axis=1)


def compute_l1_inconsistency_plain(Z_plain, obs_labels, plain_model):
    num_classes = plain_model["num_classes"]
    sample_count = Z_plain.shape[0]
    distances = np.zeros((sample_count, num_classes), dtype=np.float32)
    for c in range(num_classes):
        diff = np.abs(Z_plain - plain_model["class_mean"][c][None, :])
        distances[:, c] = np.sum(diff, axis=1)
    observed_distance = distances[np.arange(sample_count), obs_labels]
    distances[np.arange(sample_count), obs_labels] = np.inf
    return observed_distance - np.min(distances, axis=1)


def select_discriminative_channels(feats_std, labels, num_classes, keep_ratio=1.0, eps=1e-6):
    dim = feats_std.shape[1]
    if keep_ratio >= 0.999:
        return np.arange(dim)

    class_medians = []
    class_scales = []
    for c in range(num_classes):
        Xc = feats_std[labels == c]
        if len(Xc) == 0:
            class_medians.append(np.zeros(dim))
            class_scales.append(np.ones(dim))
        else:
            med, scale = robust_location_scale(Xc, eps=eps)
            class_medians.append(med)
            class_scales.append(scale)

    class_medians = np.stack(class_medians, axis=0)
    class_scales = np.stack(class_scales, axis=0)
    between = np.var(class_medians, axis=0)
    within = np.median(class_scales ** 2, axis=0) + eps
    channel_scores = between / within
    keep_dim = max(1, int(round(dim * keep_ratio)))
    return np.sort(np.argsort(channel_scores)[::-1][:keep_dim])


def fit_representation_model(feats, labels, num_classes, args):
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

    Z_norm = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    knn_models = []
    for c in range(num_classes):
        Xc = Z_norm[labels == c]
        if len(Xc) == 0:
            knn_models.append(None)
            continue
        nn = NearestNeighbors(
            n_neighbors=min(len(Xc), args.knn_k + 1),
            metric="cosine",
            algorithm="brute",
            n_jobs=-1,
        )
        nn.fit(Xc)
        knn_models.append(nn)

    return {
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "keep_idx": keep_idx,
        "class_center": np.stack(class_center, axis=0),
        "class_scale": np.stack(class_scale, axis=0),
        "class_count": np.asarray(class_count, dtype=np.int64),
        "knn_models": knn_models,
        "num_classes": num_classes,
    }


def transform_features(feats, rep_model):
    feats_std = (feats - rep_model["feat_mean"]) / rep_model["feat_std"]
    Z = feats_std[:, rep_model["keep_idx"]]
    Z_norm = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    return Z, Z_norm


def compute_energy_inconsistency(Z, obs_labels, rep_model, delta=1.5):
    num_classes = rep_model["num_classes"]
    sample_count = Z.shape[0]
    energies = np.zeros((sample_count, num_classes), dtype=np.float32)
    for c in range(num_classes):
        center = rep_model["class_center"][c]
        scale = rep_model["class_scale"][c]
        standardized = (Z - center[None, :]) / scale[None, :]
        energies[:, c] = huber_rho(standardized, delta=delta).sum(axis=1)
    observed_energy = energies[np.arange(sample_count), obs_labels]
    energies[np.arange(sample_count), obs_labels] = np.inf
    return observed_energy - np.min(energies, axis=1)


def compute_knn_inconsistency(Z_norm, obs_labels, rep_model, knn_k=10):
    num_classes = rep_model["num_classes"]
    effective_dim = Z_norm.shape[1]
    sample_count = Z_norm.shape[0]
    density = np.full((sample_count, num_classes), np.inf, dtype=np.float32)
    for c in range(num_classes):
        nn = rep_model["knn_models"][c]
        class_count = rep_model["class_count"][c]
        if nn is None or class_count == 0:
            continue
        distances, _ = nn.kneighbors(Z_norm, return_distance=True)
        class_density = np.zeros(sample_count, dtype=np.float32)
        for i in range(sample_count):
            row = distances[i]
            if obs_labels[i] == c and len(row) > 1 and row[0] < 1e-12:
                neighbor_idx = min(knn_k, len(row) - 1)
            else:
                neighbor_idx = min(knn_k - 1, len(row) - 1)
            radius = row[neighbor_idx]
            class_density[i] = (
                effective_dim * np.log(radius + 1e-12)
                + np.log(float(class_count) + 1.0)
            )
        density[:, c] = class_density
    observed_density = density[np.arange(sample_count), obs_labels]
    density[np.arange(sample_count), obs_labels] = np.inf
    return observed_density - np.min(density, axis=1)


def compute_representation_scores_full(feats, obs_labels, rep_model, plain_model, args):
    Z, Z_norm = transform_features(feats, rep_model)
    energy_score_full = compute_energy_inconsistency(
        Z, obs_labels, rep_model, delta=args.huber_delta
    )
    knn_score_full = compute_knn_inconsistency(
        Z_norm, obs_labels, rep_model, knn_k=args.knn_k
    )
    Z_plain = transform_features_plain(feats, plain_model)
    l2_score_full = compute_l2_inconsistency_plain(Z_plain, obs_labels, plain_model)
    l1_score_full = compute_l1_inconsistency_plain(Z_plain, obs_labels, plain_model)
    return energy_score_full, knn_score_full, l2_score_full, l1_score_full


def load_class_names(dataset, num_classes):
    if dataset.dataset == "cifar10":
        metadata_file, metadata_key = "batches.meta", "label_names"
    else:
        metadata_file, metadata_key = "meta", "fine_label_names"

    metadata_path = os.path.join(dataset.root, dataset.base_folder, metadata_file)
    try:
        with open(metadata_path, "rb") as f:
            metadata = pickle.load(f, encoding="latin1")
        names = metadata[metadata_key]
        names = [name.decode("utf-8") if isinstance(name, bytes) else str(name) for name in names]
        if len(names) == num_classes:
            return names
    except (OSError, KeyError, pickle.PickleError) as exc:
        print(f"Could not load class names from {metadata_path}: {exc}")
    return [f"class_{i}" for i in range(num_classes)]


def select_true_positive_examples(scores, noise_or_not, contamination, count):
    ranked = np.argsort(np.asarray(scores))[::-1]
    harmful_count = max(1, int(round(len(ranked) * contamination)))
    harmful_indices = ranked[:harmful_count]
    noise_mask = np.asarray(noise_or_not, dtype=bool)
    selected = [int(idx) for idx in harmful_indices if noise_mask[int(idx)]][:count]
    if len(selected) < count:
        raise RuntimeError(
            f"OFA identified only {len(selected)} true-positive noisy samples; "
            f"cannot draw the requested {count}. Increase --contamination."
        )
    return selected


def draw_examples(dataset, selected, scores, class_names, method, output_path, dpi):
    clean_labels = np.asarray(dataset.train_labels, dtype=np.int64)
    noisy_labels = np.asarray(dataset.train_noisy_labels, dtype=np.int64)
    ncols = min(5, len(selected))
    nrows = int(np.ceil(len(selected) / float(ncols)))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(3.0 * ncols, 3.55 * nrows), squeeze=False
    )
    axes = axes.reshape(-1)

    for rank, (ax, idx) in enumerate(zip(axes, selected), start=1):
        noisy_id = int(noisy_labels[idx])
        clean_id = int(clean_labels[idx])
        ax.imshow(np.asarray(dataset.train_data[idx], dtype=np.uint8))
        ax.set_title(
            f"#{rank}  index={idx}  OFA-{method.upper()}={float(scores[idx]):.4f}",
            fontsize=9,
        )
        ax.axis("off")
        ax.text(
            0.5, -0.08, f"Noisy label: {class_names[noisy_id]} ({noisy_id})",
            transform=ax.transAxes, ha="center", va="top", fontsize=10, color="#b42318"
        )
        ax.text(
            0.5, -0.20, f"Correct label: {class_names[clean_id]} ({clean_id})",
            transform=ax.transAxes, ha="center", va="top", fontsize=10, color="#067647"
        )

    for ax in axes[len(selected):]:
        ax.axis("off")

    fig.suptitle("True-positive noisy training samples identified by OFA", fontsize=15)
    fig.subplots_adjust(top=0.90, bottom=0.08, hspace=0.72, wspace=0.25)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    args = parse_args()
    validate_args(args)
    set_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this OFA experiment")
    device = torch.device("cuda")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    noise_type = NOISE_TYPE_MAP[args.noise_type]
    if args.noise_path is None:
        filename = "CIFAR-10_human.pt" if args.dataset == "cifar10" else "CIFAR-100_human.pt"
        args.noise_path = os.path.join(script_dir, "data", filename)

    # This dedicated script always uses the original CIFAR-N human annotations.
    train_dataset, _, num_classes, _ = input_dataset(
        args.dataset, noise_type, args.noise_path, is_human=True
    )
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        generator=generator,
        **loader_kwargs(args),
    )

    model = ResNet34(num_classes).to(device)
    train_model(model, train_loader, args, device)
    del train_loader

    feats, obs_labels, feature_indices = extract_penultimate_features(
        model, train_dataset, args, device
    )
    if not np.array_equal(feature_indices, np.arange(len(train_dataset))):
        raise RuntimeError("Feature extraction order does not match dataset indices")

    rep_model = fit_representation_model(feats, obs_labels, num_classes, args)
    plain_model = fit_plain_distance_model(feats, obs_labels, num_classes)

    # This is the same full-dataset OFA scoring path used by OFA-experiment.py.
    energy_score_full, knn_score_full, l2_score_full, l1_score_full = (
        compute_representation_scores_full(
            feats, obs_labels, rep_model, plain_model, args
        )
    )
    score_by_method = {
        "energy": energy_score_full,
        "knn": knn_score_full,
        "l2": l2_score_full,
        "l1": l1_score_full,
    }
    scores = score_by_method[args.trim_method]

    selected = select_true_positive_examples(
        scores,
        train_dataset.noise_or_not,
        args.contamination,
        args.num_examples,
    )
    class_names = load_class_names(train_dataset, num_classes)
    if args.output:
        output_path = args.output
    else:
        output_dir = os.path.join(script_dir, "ofa_noisy_examples")
        tag = f"{args.dataset}_{noise_type}_seed{args.seed}"
        output_path = os.path.join(
            output_dir, f"{tag}_ofa_{args.trim_method}_noisy_examples.png"
        )

    draw_examples(
        train_dataset,
        selected,
        scores,
        class_names,
        args.trim_method,
        output_path,
        args.dpi,
    )
    print(f"Saved OFA noisy examples to {output_path}")


if __name__ == "__main__":
    main()
