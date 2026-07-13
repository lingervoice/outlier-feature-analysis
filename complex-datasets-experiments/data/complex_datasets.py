from __future__ import print_function

import os
from collections import defaultdict

import numpy as np
import torch.utils.data as data
from PIL import Image


DEFAULT_EXTRA_ROOT = "/home/shitao/MountData/extra"


def _as_rgb(path):
    with Image.open(path) as img:
        return img.convert("RGB")


def make_class_dependent_noise(labels, num_classes, noise_rate=0.4, seed=0):
    """Deterministic class-dependent label flips.

    Each class has one target class sampled from a seed-fixed permutation. A
    noise_rate fraction of samples in every class is flipped to that target.
    """
    labels = np.asarray(labels, dtype=np.int64)
    rng = np.random.RandomState(seed)
    perm = np.arange(num_classes)
    while True:
        rng.shuffle(perm)
        if np.all(perm != np.arange(num_classes)):
            break

    noisy = labels.copy()
    for cls in range(num_classes):
        idx = np.where(labels == cls)[0]
        if len(idx) == 0:
            continue
        n_flip = int(round(len(idx) * noise_rate))
        flip_idx = rng.choice(idx, size=n_flip, replace=False)
        noisy[flip_idx] = int(perm[cls])
    return noisy


class TinyImageNetNoisy(data.Dataset):
    def __init__(self, root, train=True, transform=None, noise_rate=0.4, seed=0):
        self.root = os.path.expanduser(root)
        self.train = train
        self.transform = transform
        self.nb_classes = 200
        self.dataset = "tiny-imagenet-noise"
        self.noise_type = "class_dependent"

        if not os.path.exists(os.path.join(self.root, "wnids.txt")):
            raise FileNotFoundError(
                "Tiny-ImageNet not found. Expected wnids.txt under {}".format(self.root)
            )

        with open(os.path.join(self.root, "wnids.txt"), "r") as f:
            self.wnids = [line.strip() for line in f if line.strip()]
        self.class_to_idx = {wnid: i for i, wnid in enumerate(self.wnids)}

        if self.train:
            self.samples, self.train_labels = self._load_train_samples()
            noisy = make_class_dependent_noise(
                self.train_labels, self.nb_classes, noise_rate=noise_rate, seed=seed
            )
            self.train_noisy_labels = noisy.astype(np.int64).tolist()
            self.noise_or_not = noisy != np.asarray(self.train_labels, dtype=np.int64)
            self.actual_noise_rate = float(np.mean(self.noise_or_not))
            cnt = np.bincount(noisy, minlength=self.nb_classes)
            self.noise_prior = cnt / max(cnt.sum(), 1)
            print(
                "Tiny-ImageNet class-dependent noise: rate={:.4f}, noisy_count={}".format(
                    self.actual_noise_rate, int(self.noise_or_not.sum())
                )
            )
        else:
            self.samples, self.test_labels = self._load_val_samples()

    def _load_train_samples(self):
        samples = []
        labels = []
        train_root = os.path.join(self.root, "train")
        for wnid in self.wnids:
            img_dir = os.path.join(train_root, wnid, "images")
            cls = self.class_to_idx[wnid]
            for name in sorted(os.listdir(img_dir)):
                if name.lower().endswith((".jpeg", ".jpg", ".png")):
                    samples.append(os.path.join(img_dir, name))
                    labels.append(cls)
        return samples, labels

    def _load_val_samples(self):
        ann_path = os.path.join(self.root, "val", "val_annotations.txt")
        samples = []
        labels = []
        with open(ann_path, "r") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 2:
                    continue
                image_name, wnid = parts[0], parts[1]
                if wnid not in self.class_to_idx:
                    continue
                samples.append(os.path.join(self.root, "val", "images", image_name))
                labels.append(self.class_to_idx[wnid])
        return samples, labels

    def __getitem__(self, index):
        img = _as_rgb(self.samples[index])
        if self.train:
            target = self.train_noisy_labels[index]
        else:
            target = self.test_labels[index]
        if self.transform is not None:
            img = self.transform(img)
        return img, target, index

    def __len__(self):
        return len(self.samples)


class Clothing1MSubset(data.Dataset):
    """Clothing1M subset reader.

    Expected layout under root:
      annotations/noisy_train_key_list.txt
      annotations/noisy_label_kv.txt
      annotations/clean_label_kv.txt     optional, used for noise_or_not
      images/...                         optional prefix for relative image paths
    """

    def __init__(self, root, train=True, transform=None, samples_per_class=2000, seed=0):
        self.root = os.path.expanduser(root)
        self.train = train
        self.transform = transform
        self.nb_classes = 14
        self.dataset = "clothing1m-subset"
        self.noise_type = "real_world_noisy"

        ann_root = os.path.join(self.root, "annotations")
        noisy_kv = self._read_kv(os.path.join(ann_root, "noisy_label_kv.txt"))
        clean_kv = self._read_kv(os.path.join(ann_root, "clean_label_kv.txt"), required=False)

        if self.train:
            key_list = self._read_key_list(os.path.join(ann_root, "noisy_train_key_list.txt"))
            self.samples, self.train_labels, original_keys = self._sample_noisy_subset(
                key_list, noisy_kv, samples_per_class=samples_per_class, seed=seed
            )
            self.train_noisy_labels = list(self.train_labels)
            clean = np.array([clean_kv.get(k, noisy_kv[k]) for k in original_keys], dtype=np.int64)
            noisy = np.asarray(self.train_noisy_labels, dtype=np.int64)
            self.noise_or_not = noisy != clean
            if not clean_kv:
                print(
                    "Warning: clean_label_kv.txt is missing; Clothing1M noise_or_not is unknown "
                    "and will be all False. Detection precision/recall need clean labels."
                )
            self.actual_noise_rate = float(np.mean(self.noise_or_not))
            cnt = np.bincount(noisy, minlength=self.nb_classes)
            self.noise_prior = cnt / max(cnt.sum(), 1)
        else:
            key_list = self._read_key_list(
                os.path.join(ann_root, "clean_test_key_list.txt"), required=False
            )
            if not key_list:
                key_list = self._read_key_list(
                    os.path.join(ann_root, "clean_val_key_list.txt"), required=False
                )
            if not key_list:
                key_list = list(clean_kv.keys())
            self.samples, self.test_labels = self._load_clean_split(key_list, clean_kv or noisy_kv)

    def _resolve_path(self, key):
        if os.path.isabs(key) and os.path.exists(key):
            return key
        cand = os.path.join(self.root, key)
        if os.path.exists(cand):
            return cand
        return os.path.join(self.root, "images", key)

    @staticmethod
    def _read_key_list(path, required=True):
        if not os.path.exists(path):
            if required:
                raise FileNotFoundError(path)
            return []
        with open(path, "r") as f:
            return [line.strip().split()[0] for line in f if line.strip()]

    @staticmethod
    def _read_kv(path, required=True):
        if not os.path.exists(path):
            if required:
                raise FileNotFoundError(path)
            return {}
        kv = {}
        with open(path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    kv[parts[0]] = int(parts[1])
        return kv

    def _sample_noisy_subset(self, keys, noisy_kv, samples_per_class, seed):
        by_class = defaultdict(list)
        for key in keys:
            if key in noisy_kv:
                by_class[int(noisy_kv[key])].append(key)

        rng = np.random.RandomState(seed)
        chosen = []
        for cls in range(self.nb_classes):
            cls_keys = np.asarray(by_class.get(cls, []), dtype=object)
            rng.shuffle(cls_keys)
            chosen.extend(cls_keys[:samples_per_class].tolist())
        rng.shuffle(chosen)

        paths = [self._resolve_path(k) for k in chosen]
        labels = [int(noisy_kv[k]) for k in chosen]
        missing = [p for p in paths if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(
                "Missing Clothing1M image files, first missing path: {}".format(missing[0])
            )
        print(
            "Clothing1M subset: {} samples, up to {} per noisy class".format(
                len(paths), samples_per_class
            )
        )
        return paths, labels, chosen

    def _load_clean_split(self, keys, label_kv):
        samples = []
        labels = []
        for key in keys:
            if key not in label_kv:
                continue
            path = self._resolve_path(key)
            if os.path.exists(path):
                samples.append(path)
                labels.append(int(label_kv[key]))
        if not samples:
            raise FileNotFoundError("No Clothing1M clean validation/test images found under {}".format(self.root))
        return samples, labels

    def __getitem__(self, index):
        img = _as_rgb(self.samples[index])
        target = self.train_noisy_labels[index] if self.train else self.test_labels[index]
        if self.transform is not None:
            img = self.transform(img)
        return img, target, index

    def __len__(self):
        return len(self.samples)
