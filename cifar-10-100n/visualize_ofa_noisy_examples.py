# -*- coding:utf-8 -*-
"""Load a trained CIFAR-10N ResNet34 checkpoint and visualize OFA findings."""

import argparse
import os
import sys

import numpy as np
import torch


WORKFLOW_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(WORKFLOW_DIR, "..", "cifar-10-100n"))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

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
    parser = argparse.ArgumentParser(description="Visualize OFA samples from saved weights")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--noise_type", choices=tuple(NOISE_TYPE_MAP), default="aggre")
    parser.add_argument("--noise_path", type=str, default="")
    parser.add_argument("--contamination", type=float, default=0.05)
    parser.add_argument("--trim_method", choices=("energy", "knn", "l2", "l1"), default="knn")
    parser.add_argument("--knn_k", type=int, default=10)
    parser.add_argument("--huber_delta", type=float, default=1.5)
    parser.add_argument("--channel_keep_ratio", type=float, default=1.0)
    parser.add_argument("--feature_batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_examples", type=int, default=10)
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--dpi", type=int, default=250)
    return parser.parse_args()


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


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for feature extraction")
    if not 0.0 < args.contamination < 0.5:
        raise ValueError("--contamination must be between 0 and 0.5")

    ofa.set_seed(args.seed)
    device = torch.device("cuda")
    noise_type = NOISE_TYPE_MAP[args.noise_type]
    state_dict, metadata = load_checkpoint(args.weights, device)
    checkpoint_noise = metadata.get("noise_type")
    if checkpoint_noise is not None and checkpoint_noise != noise_type:
        raise ValueError(
            f"Checkpoint noise_type={checkpoint_noise}, but --noise_type maps to {noise_type}"
        )

    noise_path = args.noise_path or os.path.join(PROJECT_DIR, "data", "CIFAR-10_human.pt")
    train_dataset, _, num_classes, _ = input_dataset(
        "cifar10", noise_type, noise_path, is_human=True
    )
    model = ResNet34(num_classes).to(device)
    model.load_state_dict(state_dict, strict=True)

    feats, obs_labels, feature_indices = ofa.extract_penultimate_features(
        model, train_dataset, args, device
    )
    if not np.array_equal(feature_indices, np.arange(len(train_dataset))):
        raise RuntimeError("Feature extraction order does not match dataset indices")

    rep_model = ofa.fit_representation_model(feats, obs_labels, num_classes, args)
    plain_model = ofa.fit_plain_distance_model(feats, obs_labels, num_classes)
    energy_score_full, knn_score_full, l2_score_full, l1_score_full = (
        ofa.compute_representation_scores_full(
            feats, obs_labels, rep_model, plain_model, args
        )
    )
    scores = {
        "energy": energy_score_full,
        "knn": knn_score_full,
        "l2": l2_score_full,
        "l1": l1_score_full,
    }[args.trim_method]
    selected = ofa.select_true_positive_examples(
        scores, train_dataset.noise_or_not, args.contamination, args.num_examples
    )

    if args.output:
        output_path = args.output
    else:
        output_dir = os.path.join(WORKFLOW_DIR, "outputs")
        checkpoint_seed = metadata.get("seed", args.seed)
        output_path = os.path.join(
            output_dir,
            f"cifar10_{noise_type}_seed{checkpoint_seed}_ofa_{args.trim_method}_examples.png",
        )

    class_names = ofa.load_class_names(train_dataset, num_classes)
    ofa.draw_examples(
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
