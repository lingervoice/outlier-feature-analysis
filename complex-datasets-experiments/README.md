# Complex Noisy Dataset Experiments

This folder contains complex-dataset variants of the CIFAR noisy-sample
detection experiments.

## Tiny-ImageNet noise

The loader keeps the full Tiny-ImageNet train split unchanged: 200 classes,
500 train images per class, 100000 train images total.

Synthetic class-dependent noise is generated deterministically at load time.
Each clean class is mapped to one fixed wrong class by a seed-fixed
permutation, and `TINY_IMAGENET_NOISE_RATE` of that class is flipped.

Default noise rate:

```bash
TINY_IMAGENET_NOISE_RATE=0.2
```

## Run examples

From this directory:

```bash
python OFA_direct_baselines_complex.py \
  --dataset tiny-imagenet-noise \
  --noise_type clean \
  --n_epoch 50 \
  --batch_size 128 \
  --test_batch_size 256 \
  --report_dir ./reports_tiny_direct \
  --compare_retrain \
  --retrain_methods cleanlab,el2n,prototype,deep_knn \
  --seed 0 \
  --contamination 0.05
```

```bash
python OFA-experiment-complex.py \
  --dataset tiny-imagenet-noise \
  --noise_type clean \
  --n_epoch 50 \
  --report_dir ./reports_tiny_ofa \
  --compare_retrain \
  --retrain_methods oga,knn,l1,l2 \
  --seed 0 \
  --contamination 0.05
```

```bash
python baseline-experiment-influence-complex.py \
  --dataset tiny-imagenet-noise \
  --noise_type clean \
  --n_epoch 50 \
  --report_dir ./reports_tiny_influence \
  --seed 0 \
  --contamination 0.05
```

Use `--noise_path /path/to/root` to override the default dataset root.

## Cost controls

For Tiny-ImageNet, the last-layer gradient has dimension `200*512=102400`.
The complex OFA scripts therefore project each per-sample OGA gradient as it is
computed instead of storing the full matrix. Default projection dimension:

```bash
OGA_PROJ_DIM=512
```

The influence-baseline script still needs the full per-sample final-layer
gradient tensor for its Hessian/influence approximation. Full Tiny-ImageNet is
blocked by default to avoid accidental out-of-memory runs. Override only if the
machine has enough memory:

```bash
ALLOW_LARGE_INFLUENCE=1 python baseline-experiment-influence-complex.py ...
```
