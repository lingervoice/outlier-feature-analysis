# -*- coding:utf-8 -*-
"""Benchmark noisy-sample methods using one saved CIFAR-10N ResNet34."""

import argparse
import csv
import os
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import IsolationForest
from sklearn.random_projection import SparseRandomProjection
from torch.utils.data import DataLoader
from tqdm import tqdm


WORKFLOW_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(WORKFLOW_DIR, "..", "cifar-10-100n"))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import OFA_direct_baselines as direct
import ofa_noisy_examples as ofa
from data.datasets import input_dataset
from models import ResNet34


NOISE_TYPE_MAP = {
    "aggre": "aggre_label",
    "worst": "worse_label",
    "rand1": "random_label1",
    "rand2": "random_label2",
    "rand3": "random_label3",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark CIFAR-10N sample-scoring methods")
    parser.add_argument("--weights", type=str, required=True, default="./weights/resnet_cifar10_aggre_label_42.pt")
    parser.add_argument("--noise_type", choices=tuple(NOISE_TYPE_MAP), default="aggre")
    parser.add_argument("--noise_path", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--contamination", type=float, default=0.05)
    parser.add_argument("--knn_k", type=int, default=10)
    parser.add_argument(
        "--ofa_knn_query_batch_size",
        type=int,
        default=2048,
        help="query batch size for exact blockwise CUDA OFA-KNN",
    )
    parser.add_argument(
        "--verify_ofa_knn",
        action="store_true",
        help="compare CUDA OFA-KNN with the original sklearn implementation (not timed)",
    )
    parser.add_argument("--deep_knn_k", type=int, default=50)
    parser.add_argument("--channel_keep_ratio", type=float, default=1.0)
    parser.add_argument("--cleanlab_score_method", type=str, default="normalized_margin")
    parser.add_argument("--lissa_iterations", type=int, default=10)
    parser.add_argument("--gradient_batch_size", type=int, default=512)
    parser.add_argument(
        "--gradient_projection_dim",
        type=int,
        default=0,
        help="0 uses exact 5120-D gradients; positive values enable sparse random projection",
    )
    parser.add_argument("--output", type=str, default="")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def loader_options(args):
    options = {"num_workers": args.num_workers, "pin_memory": True}
    if args.num_workers > 0:
        options.update({"persistent_workers": True, "prefetch_factor": 4})
    return options


def load_checkpoint(path, device):
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"], checkpoint
    if isinstance(checkpoint, dict):
        return checkpoint, {}
    raise TypeError(f"Unsupported checkpoint format: {type(checkpoint).__name__}")


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(function, uses_cuda=False):
    if uses_cuda:
        synchronize()
    start = time.perf_counter()
    result = function()
    if uses_cuda:
        synchronize()
    return result, time.perf_counter() - start


def collect_shared_features(model, dataset, args, device):
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        **loader_options(args),
    )
    feature_store = {}
    features, probs_all, labels_all, indices_all = [], [], [], []

    def hook_fn(module, inputs, output):
        feature_store["feat"] = inputs[0].detach()

    handle = model.linear.register_forward_hook(hook_fn)
    model.eval()
    try:
        with torch.no_grad():
            for images, labels, indices in tqdm(loader, desc="Shared model feature extraction"):
                images = images.to(device, non_blocking=True)
                logits = model(images)
                features.append(feature_store["feat"].cpu().numpy())
                probs_all.append(F.softmax(logits, dim=1).cpu().numpy())
                labels_all.append(labels.numpy())
                indices_all.append(indices.numpy())
    finally:
        handle.remove()

    indices_all = np.concatenate(indices_all).astype(np.int64)
    order = np.argsort(indices_all)
    return (
        np.concatenate(features)[order].astype(np.float32, copy=False),
        np.concatenate(probs_all)[order].astype(np.float32, copy=False),
        np.concatenate(labels_all)[order].astype(np.int64, copy=False),
        indices_all[order],
    )


def build_gradient_features(features, probs, labels, args):
    sample_count, feature_dim = features.shape
    num_classes = probs.shape[1]
    full_dim = num_classes * feature_dim
    projection_dim = args.gradient_projection_dim
    projector = None
    stored_dim = full_dim
    if 0 < projection_dim < full_dim:
        projector = SparseRandomProjection(n_components=projection_dim, random_state=args.seed)
        projector.fit(np.zeros((1, full_dim), dtype=np.float32))
        stored_dim = projection_dim

    gradients = np.empty((sample_count, stored_dim), dtype=np.float32)
    full_norms = np.empty(sample_count, dtype=np.float32)
    for start in tqdm(range(0, sample_count, args.gradient_batch_size), desc="Gradient features"):
        end = min(sample_count, start + args.gradient_batch_size)
        errors = probs[start:end].copy()
        errors[np.arange(end - start), labels[start:end]] -= 1.0
        batch = (errors[:, :, None] * features[start:end, None, :]).reshape(end - start, -1)
        full_norms[start:end] = np.linalg.norm(batch, axis=1) + 1e-12
        if projector is not None:
            batch = projector.transform(batch).astype(np.float32, copy=False)
        gradients[start:end] = batch
    return gradients, full_norms


def compute_oga(gradients, full_norms, args):
    normalized = gradients / full_norms[:, None]
    detector = IsolationForest(
        contamination=args.contamination, random_state=args.seed, n_jobs=-1
    )
    detector.fit(normalized)
    return -detector.score_samples(normalized)


def prepare_ofa_knn_features(features, labels, num_classes, channel_keep_ratio):
    """Build only the representation state used by OFA-KNN."""
    standardized, _, _ = ofa.global_standardize(features)
    keep_indices = ofa.select_discriminative_channels(
        standardized,
        labels,
        num_classes,
        keep_ratio=channel_keep_ratio,
    )
    selected = standardized[:, keep_indices]
    normalized = selected / (np.linalg.norm(selected, axis=1, keepdims=True) + 1e-12)
    return normalized.astype(np.float32, copy=False)


def compute_ofa_knn_exact_blockwise(
    normalized_features,
    labels,
    num_classes,
    knn_k,
    query_batch_size,
    device,
):
    """Compute the original class-balanced OFA-KNN score with exact blockwise search."""
    if knn_k < 1:
        raise ValueError("--knn_k must be positive")
    if query_batch_size < 1:
        raise ValueError("--ofa_knn_query_batch_size must be positive")

    features = torch.as_tensor(normalized_features, dtype=torch.float32, device=device)
    label_tensor = torch.as_tensor(labels, dtype=torch.long, device=device)

    # sklearn's cosine metric normalizes its inputs internally, including inputs
    # that are already normalized by the OFA representation transform.
    norms = torch.linalg.vector_norm(features, dim=1, keepdim=True)
    features = features / torch.where(norms > 0, norms, torch.ones_like(norms))

    sample_count, effective_dim = features.shape
    observed_density = torch.empty(sample_count, dtype=torch.float32, device=device)
    best_other_density = torch.full(
        (sample_count,), float("inf"), dtype=torch.float32, device=device
    )

    previous_tf32 = None
    if device.type == "cuda":
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for class_id in tqdm(range(num_classes), desc="Exact CUDA OFA-KNN"):
            class_mask = label_tensor == class_id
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
                    distances,
                    k=neighbor_count,
                    dim=1,
                    largest=False,
                    sorted=True,
                ).values

                batch_labels = label_tensor[start:end]
                radius_indices = torch.full(
                    (end - start,),
                    min(knn_k - 1, neighbor_count - 1),
                    dtype=torch.long,
                    device=device,
                )
                # Every query is part of its observed-class reference set. Skip that
                # exact self-match explicitly; CUDA matmul can represent its cosine
                # distance as about 1e-7 instead of sklearn's zero.
                skip_self = (batch_labels == class_id) & (neighbor_count > 1)
                radius_indices[skip_self] = min(knn_k, neighbor_count - 1)
                radius = nearest.gather(1, radius_indices[:, None]).squeeze(1)
                class_density = effective_dim * torch.log(radius + 1e-12) + class_offset

                own_class = batch_labels == class_id
                observed_batch = observed_density[start:end]
                observed_batch[own_class] = class_density[own_class]
                other_class = ~own_class
                current_best = best_other_density[start:end]
                current_best[other_class] = torch.minimum(
                    current_best[other_class], class_density[other_class]
                )
    finally:
        if previous_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32

    return (observed_density - best_other_density).cpu().numpy()


def compute_ofa_knn_sklearn_reference(
    normalized_features, labels, model_info, knn_k
):
    """Deterministic sklearn reference with explicit training self-exclusion."""
    sample_count, effective_dim = normalized_features.shape
    num_classes = model_info["num_classes"]
    density = np.full((sample_count, num_classes), np.inf, dtype=np.float32)
    row_indices = np.arange(sample_count)
    for class_id in range(num_classes):
        model = model_info["knn_models"][class_id]
        class_count = model_info["class_count"][class_id]
        if model is None or class_count == 0:
            continue
        distances, _ = model.kneighbors(normalized_features, return_distance=True)
        radius_indices = np.full(
            sample_count,
            min(knn_k - 1, distances.shape[1] - 1),
            dtype=np.int64,
        )
        same_class = labels == class_id
        if distances.shape[1] > 1:
            radius_indices[same_class] = min(knn_k, distances.shape[1] - 1)
        radius = distances[row_indices, radius_indices]
        density[:, class_id] = (
            effective_dim * np.log(radius + 1e-12)
            + np.log(float(class_count) + 1.0)
        )
    observed_density = density[row_indices, labels].copy()
    density[row_indices, labels] = np.inf
    return observed_density - np.min(density, axis=1)


def verify_ofa_knn_scores(
    optimized_scores,
    features,
    labels,
    num_classes,
    ofa_args,
    contamination,
):
    model_info = ofa.fit_representation_model(features, labels, num_classes, ofa_args)
    _, normalized = ofa.transform_features(features, model_info)
    reference_scores = compute_ofa_knn_sklearn_reference(
        normalized, labels, model_info, ofa_args.knn_k
    )
    if not np.allclose(optimized_scores, reference_scores, rtol=1e-4, atol=1e-4):
        max_error = float(np.max(np.abs(optimized_scores - reference_scores)))
        raise RuntimeError(f"CUDA OFA-KNN score verification failed; max error={max_error}")

    selected_count = max(1, int(len(labels) * contamination))
    optimized_selection = np.argsort(optimized_scores)[::-1][:selected_count]
    reference_selection = np.argsort(reference_scores)[::-1][:selected_count]
    if not np.array_equal(optimized_selection, reference_selection):
        difference_count = len(
            set(optimized_selection.tolist()) ^ set(reference_selection.tolist())
        )
        raise RuntimeError(
            "CUDA OFA-KNN selected-sample verification failed; "
            f"symmetric difference={difference_count}"
        )
    max_error = float(np.max(np.abs(optimized_scores - reference_scores)))
    print(
        "OFA-KNN verification passed: "
        f"max_score_error={max_error:.6g}, selected_count={selected_count}"
    )


def compute_el2n_from_checkpoint(metadata):
    if "el2n_sum" not in metadata or "el2n_count" not in metadata:
        raise RuntimeError(
            "Checkpoint has no EL2N dynamics. Recreate it with train.py."
        )
    dynamics = {
        "el2n_sum": np.asarray(metadata["el2n_sum"]),
        "el2n_count": np.asarray(metadata["el2n_count"]),
    }
    return direct.compute_el2n_scores(dynamics)


def influence_identity(G):
    validation_mean = G.mean(dim=0)
    return -(G.mv(validation_mean))


def influence_datainf(G, lambda_const_param=10):
    sample_count, dim = G.shape
    validation_mean = G.mean(dim=0)
    norm2 = torch.sum(G * G, dim=1)
    lambda_const = torch.clamp(
        torch.mean(norm2 / float(dim)) / float(lambda_const_param), min=1e-12
    )
    coefficients = G.mv(validation_mean) / (lambda_const + norm2)
    hvp = (validation_mean - G.t().mv(coefficients) / float(sample_count)) / lambda_const
    return -(G.mv(hvp))


def influence_lissa(G, iterations=10, lambda_const_param=10):
    sample_count, dim = G.shape
    validation_mean = G.mean(dim=0)
    norm2 = torch.sum(G * G, dim=1)
    lambda_const = torch.clamp(
        torch.mean(norm2 / float(dim)) / float(lambda_const_param), min=1e-12
    )
    running_hvp = validation_mean.clone()
    for _ in range(iterations):
        hvp_tmp = G.t().mv(G.mv(running_hvp)) / float(sample_count)
        hvp_tmp = hvp_tmp - lambda_const * running_hvp
        running_hvp = validation_mean + running_hvp - hvp_tmp
    return -(G.mv(running_hvp))


def influence_self_datainf(G, lambda_const_param=10):
    dim = float(G.shape[1])
    norm2 = torch.sum(G * G, dim=1)
    lambda_const = torch.clamp((norm2 / dim) / float(lambda_const_param), min=1e-12)
    return -(norm2 / (lambda_const + norm2))


def influence_self_lissa(G, iterations=10, lambda_const_param=10):
    dim = float(G.shape[1])
    norm2 = torch.sum(G * G, dim=1)
    lambda_const = torch.clamp((norm2 / dim) / float(lambda_const_param), min=1e-12)
    coefficients = torch.ones_like(norm2)
    for _ in range(iterations):
        coefficients = 1.0 + coefficients - coefficients * (norm2 - lambda_const)
    return -(coefficients * norm2)


def add_row(rows, source, method, group, extraction_s, computation_s, note=""):
    rows.append(
        {
            "source_script": source,
            "method": method,
            "feature_group": group,
            "feature_extraction_s": extraction_s,
            "computation_s": computation_s,
            "total_s": extraction_s + computation_s,
            "note": note,
        }
    )
    print(
        f"[{source}] {method}: extraction={extraction_s:.4f}s, "
        f"computation={computation_s:.4f}s, total={extraction_s + computation_s:.4f}s"
    )


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for shared model feature extraction")
    set_seed(args.seed)
    device = torch.device("cuda")
    noise_type = NOISE_TYPE_MAP[args.noise_type]
    state_dict, metadata = load_checkpoint(args.weights, device)
    checkpoint_noise = metadata.get("noise_type")
    if checkpoint_noise is not None and checkpoint_noise != noise_type:
        raise ValueError(f"Checkpoint noise_type={checkpoint_noise}, requested={noise_type}")

    noise_path = args.noise_path or os.path.join(PROJECT_DIR, "data", "CIFAR-10_human.pt")
    train_dataset, _, num_classes, _ = input_dataset(
        "cifar10", noise_type, noise_path, is_human=True
    )
    model = ResNet34(num_classes).to(device)
    model.load_state_dict(state_dict, strict=True)

    shared_outputs, forward_time = timed(
        lambda: collect_shared_features(model, train_dataset, args, device), uses_cuda=True
    )
    features, probs, labels, indices = shared_outputs
    if not np.array_equal(indices, np.arange(len(train_dataset))):
        raise RuntimeError("Shared feature extraction index mismatch")

    gradient_result, gradient_build_time = timed(
        lambda: build_gradient_features(features, probs, labels, args)
    )
    gradients, full_gradient_norms = gradient_result
    gradient_extraction_time = forward_time + gradient_build_time
    gradient_note = (
        "exact full last-layer gradients"
        if args.gradient_projection_dim <= 0
        else f"sparse random projection to {args.gradient_projection_dim} dimensions"
    )

    rows = []
    ofa_args = SimpleNamespace(
        channel_keep_ratio=args.channel_keep_ratio,
        knn_k=args.knn_k,
    )

    _, elapsed = timed(lambda: compute_oga(gradients, full_gradient_norms, args))
    add_row(rows, "OFA-experiment.py", "oga", "last_layer_gradients", gradient_extraction_time, elapsed, gradient_note)

    def ofa_knn():
        normalized = prepare_ofa_knn_features(
            features, labels, num_classes, args.channel_keep_ratio
        )
        return compute_ofa_knn_exact_blockwise(
            normalized,
            labels,
            num_classes,
            args.knn_k,
            args.ofa_knn_query_batch_size,
            device,
        )

    knn_scores, elapsed = timed(ofa_knn, uses_cuda=True)
    add_row(
        rows,
        "OFA-experiment.py",
        "knn",
        "shared_forward",
        forward_time,
        elapsed,
        f"exact blockwise CUDA cosine KNN; query_batch_size={args.ofa_knn_query_batch_size}",
    )
    if args.verify_ofa_knn:
        verify_ofa_knn_scores(
            knn_scores,
            features,
            labels,
            num_classes,
            ofa_args,
            args.contamination,
        )

    def ofa_l2():
        plain = ofa.fit_plain_distance_model(features, labels, num_classes)
        standardized = ofa.transform_features_plain(features, plain)
        return ofa.compute_l2_inconsistency_plain(standardized, labels, plain)

    _, elapsed = timed(ofa_l2)
    add_row(rows, "OFA-experiment.py", "l2", "shared_forward", forward_time, elapsed)

    def ofa_l1():
        plain = ofa.fit_plain_distance_model(features, labels, num_classes)
        standardized = ofa.transform_features_plain(features, plain)
        return ofa.compute_l1_inconsistency_plain(standardized, labels, plain)

    _, elapsed = timed(ofa_l1)
    add_row(rows, "OFA-experiment.py", "l1", "shared_forward", forward_time, elapsed)

    _, elapsed = timed(
        lambda: direct.compute_cleanlab_confident_learning_scores(
            probs, labels, method=args.cleanlab_score_method
        )
    )
    add_row(rows, "OFA_direct_baselines.py", "cleanlab", "shared_forward", forward_time, elapsed)

    _, elapsed = timed(lambda: compute_el2n_from_checkpoint(metadata))
    add_row(
        rows,
        "OFA_direct_baselines.py",
        "el2n",
        "training_dynamics_checkpoint",
        0.0,
        elapsed,
        "early-epoch EL2N dynamics loaded from checkpoint",
    )

    _, elapsed = timed(lambda: direct.compute_prototype_based_scores(features, labels, num_classes))
    add_row(rows, "OFA_direct_baselines.py", "prototype", "shared_forward", forward_time, elapsed)

    _, elapsed = timed(
        lambda: direct.compute_deep_knn_label_consistency_scores(
            features, labels, k=args.deep_knn_k
        )
    )
    add_row(rows, "OFA_direct_baselines.py", "deep_knn", "shared_forward", forward_time, elapsed)

    G = torch.from_numpy(np.asarray(gradients, dtype=np.float32))
    influence_methods = [
        ("identity", lambda: influence_identity(G)),
        ("datainf", lambda: influence_datainf(G)),
        ("lissa", lambda: influence_lissa(G, args.lissa_iterations)),
        ("self_datainf", lambda: influence_self_datainf(G)),
        ("self_lissa", lambda: influence_self_lissa(G, args.lissa_iterations)),
    ]
    for method, function in influence_methods:
        _, elapsed = timed(function)
        add_row(
            rows,
            "baseline-experiment-influence.py",
            method,
            "last_layer_gradients",
            gradient_extraction_time,
            elapsed,
            gradient_note,
        )

    output_path = args.output or os.path.join(
        WORKFLOW_DIR,
        f"timing_cifar10_{noise_type}_seed{metadata.get('seed', args.seed)}.csv",
    )
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved timing report to {output_path}")


if __name__ == "__main__":
    main()
