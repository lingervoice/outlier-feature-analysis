# -*- coding:utf-8 -*-
"""Train ResNet34 on CIFAR-10N and save a reusable checkpoint."""

import argparse
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


WORKFLOW_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(WORKFLOW_DIR, "..", "cifar-10-100n"))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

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
    parser = argparse.ArgumentParser(description="Train ResNet34 on CIFAR-10N")
    parser.add_argument("--noise_type", choices=tuple(NOISE_TYPE_MAP), default="aggre")
    parser.add_argument("--noise_path", type=str, default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n_epoch", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--test_batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--print_freq", type=int, default=50)
    parser.add_argument("--el2n_epochs", type=int, default=10)
    parser.add_argument("--weights_dir", type=str, default=os.path.join(WORKFLOW_DIR, "weights"))
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def loader_options(args):
    options = {
        "num_workers": args.num_workers,
        "pin_memory": True,
        "worker_init_fn": seed_worker,
    }
    if args.num_workers > 0:
        options.update({"persistent_workers": True, "prefetch_factor": 4})
    return options


def learning_rate(epoch, base_lr):
    return base_lr if epoch < 60 else base_lr * 0.1


def train_epoch(model, loader, optimizer, device, epoch, args, dynamics):
    model.train()
    loss_sum = 0.0
    correct = 0
    total = 0

    for step, (images, labels, indices) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)

        if epoch < args.el2n_epochs:
            with torch.no_grad():
                probs = F.softmax(logits, dim=1)
                onehot = torch.zeros_like(probs)
                onehot.scatter_(1, labels.view(-1, 1), 1.0)
                el2n = torch.norm(probs - onehot, p=2, dim=1).cpu().numpy()
                index_array = indices.numpy().astype(np.int64)
                dynamics["el2n_sum"][index_array] += el2n
                dynamics["el2n_count"][index_array] += 1

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        loss_sum += float(loss.item()) * batch_size
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        total += batch_size

        if step % args.print_freq == 0:
            print(
                f"Epoch [{epoch + 1}/{args.n_epoch}] Iter [{step}/{len(loader)}] "
                f"loss={loss.item():.4f} acc={100.0 * correct / total:.2f}%"
            )

    return loss_sum / total, 100.0 * correct / total


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels, _ in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            predictions = model(images).argmax(dim=1)
            correct += int((predictions == labels).sum().item())
            total += labels.size(0)
    return 100.0 * correct / total


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to train ResNet34")
    if args.n_epoch < 1:
        raise ValueError("--n_epoch must be positive")

    set_seed(args.seed)
    device = torch.device("cuda")
    noise_type = NOISE_TYPE_MAP[args.noise_type]
    noise_path = args.noise_path or os.path.join(PROJECT_DIR, "data", "CIFAR-10_human.pt")
    train_dataset, test_dataset, num_classes, _ = input_dataset(
        "cifar10", noise_type, noise_path, is_human=True
    )

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        generator=generator,
        **loader_options(args),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.test_batch_size,
        shuffle=False,
        drop_last=False,
        **loader_options(args),
    )

    model = ResNet34(num_classes).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr, momentum=0.9, weight_decay=0.0005
    )
    dynamics = {
        "el2n_sum": np.zeros(len(train_dataset), dtype=np.float64),
        "el2n_count": np.zeros(len(train_dataset), dtype=np.int64),
    }

    for epoch in range(args.n_epoch):
        current_lr = learning_rate(epoch, args.lr)
        for group in optimizer.param_groups:
            group["lr"] = current_lr
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, device, epoch, args, dynamics
        )
        test_acc = evaluate(model, test_loader, device)
        print(
            f"Epoch [{epoch + 1}/{args.n_epoch}] complete: "
            f"loss={train_loss:.4f}, train_acc={train_acc:.2f}%, test_acc={test_acc:.2f}%"
        )

    os.makedirs(args.weights_dir, exist_ok=True)
    checkpoint_name = f"resnet_cifar10_{args.noise_type}_{args.seed}.pt"
    checkpoint_path = os.path.join(args.weights_dir, checkpoint_name)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "architecture": "resnet34",
            "dataset": "cifar10",
            "noise_type": noise_type,
            "seed": args.seed,
            "num_classes": num_classes,
            "n_epoch": args.n_epoch,
            "lr": args.lr,
            "el2n_epochs": args.el2n_epochs,
            "el2n_sum": dynamics["el2n_sum"],
            "el2n_count": dynamics["el2n_count"],
        },
        checkpoint_path,
    )
    print(f"Saved checkpoint to {checkpoint_path}")


if __name__ == "__main__":
    main()
