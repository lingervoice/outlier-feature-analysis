import os
import numpy as np
import torchvision.transforms as transforms
from .cifar import CIFAR10, CIFAR100
from .complex_datasets import DEFAULT_EXTRA_ROOT, Clothing1MSubset, TinyImageNetNoisy

train_cifar10_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

test_cifar10_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

train_cifar100_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
])

test_cifar100_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
])

train_imagenet64_transform = transforms.Compose([
    transforms.RandomResizedCrop(64, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

test_imagenet64_transform = transforms.Compose([
    transforms.Resize(64),
    transforms.CenterCrop(64),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def input_dataset(dataset, noise_type, noise_path, is_human,
                  imb_factor=None, lt_seed=0, lt_with_noise=False, lt_sample_by_noisy=False):
    """
    imb_factor: None 表示不开长尾；否则为 N_min/N_max，如 0.01(=IF100), 0.02(=IF50), 0.1(=IF10)
    lt_with_noise: 是否允许在 noisy label 数据上叠加长尾（默认 False：建议先分开跑）
    lt_sample_by_noisy: 若叠加长尾时，是否按 noisy label 做分布（默认 False：按 clean label 做长尾）
    """
    if dataset == 'cifar10':
        train_dataset = CIFAR10(root='~/data/',
                                download=True,
                                train=True,
                                transform=train_cifar10_transform,
                                noise_type=noise_type,
                                noise_path=noise_path, is_human=is_human
                                )
        test_dataset = CIFAR10(root='~/data/',
                               download=False,
                               train=False,
                               transform=test_cifar10_transform,
                               noise_type=noise_path  #'clean'
                               )
        num_classes = 10
        num_training_samples = 50000
    elif dataset == 'cifar100':
        train_dataset = CIFAR100(root='~/data/',
                                 download=True,
                                 train=True,
                                 transform=train_cifar100_transform,
                                 noise_type=noise_type,
                                 noise_path=noise_path, is_human=is_human
                                 )
        test_dataset = CIFAR100(root='~/data/',
                                download=False,
                                train=False,
                                transform=test_cifar100_transform,
                                noise_type=noise_path  #'clean'
                                )
        num_classes = 100
        num_training_samples = 50000
    elif dataset in ('tiny-imagenet-noise', 'tiny_imagenet_noise', 'tinyimagenet'):
        tiny_root = noise_path or os.environ.get(
            "TINY_IMAGENET_ROOT",
            DEFAULT_EXTRA_ROOT + "/tiny-imagenet-noise/tiny-imagenet-200",
        )
        noise_rate = float(os.environ.get("TINY_IMAGENET_NOISE_RATE", "0.2"))
        train_dataset = TinyImageNetNoisy(
            root=tiny_root,
            train=True,
            transform=train_imagenet64_transform,
            noise_rate=noise_rate,
            seed=lt_seed,
        )
        test_dataset = TinyImageNetNoisy(
            root=tiny_root,
            train=False,
            transform=test_imagenet64_transform,
            noise_rate=noise_rate,
            seed=lt_seed,
        )
        num_classes = 200
        num_training_samples = len(train_dataset)
    elif dataset in ('clothing1m-subset', 'clothing1m_subset', 'clothing1m'):
        clothing_root = noise_path or os.environ.get(
            "CLOTHING1M_ROOT",
            DEFAULT_EXTRA_ROOT + "/clothing1m-subset",
        )
        samples_per_class = int(os.environ.get("CLOTHING1M_SAMPLES_PER_CLASS", "2000"))
        train_dataset = Clothing1MSubset(
            root=clothing_root,
            train=True,
            transform=train_imagenet64_transform,
            samples_per_class=samples_per_class,
            seed=lt_seed,
        )
        test_dataset = Clothing1MSubset(
            root=clothing_root,
            train=False,
            transform=test_imagenet64_transform,
            samples_per_class=samples_per_class,
            seed=lt_seed,
        )
        num_classes = 14
        num_training_samples = len(train_dataset)
    elif dataset in ('webvision-small', 'webvision_small', 'webvision'):
        raise NotImplementedError("WebVision small is intentionally skipped for now.")
    else:
        raise NameError(f'Undefined dataset {dataset}')

    # ====== 新增：可选长尾裁剪，只对 train 生效 ======
    if imb_factor is not None:
        # 如果你不希望 noisy+LT 同时运行，则这里做保护
        print(noise_type)
        print(lt_with_noise)
        if (noise_type is not None) and (noise_type != 'clean_label') and (not lt_with_noise):
            raise ValueError(
                "你当前设置了 noisy 数据，同时开启了长尾。建议先分别运行；若确实要结合，请设置 lt_with_noise=True。")

        train_dataset.make_imbalanced(imb_factor=imb_factor, seed=lt_seed, sample_by_noisy=lt_sample_by_noisy)

    num_training_samples = len(train_dataset)  # 不再固定 50000
    return train_dataset, test_dataset, num_classes, num_training_samples
