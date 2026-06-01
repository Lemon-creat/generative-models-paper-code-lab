# DDPM Project Version

This is the research-repo-style DDPM implementation.

It is still intentionally small, but it separates the main responsibilities:

```text
configs/          experiment settings
ddpm_project/     reusable package code
train.py          training CLI
sample.py         sampling CLI
tests/            smoke tests
```

## What This Version Adds

Compared with `../handwrite/minimal_ddpm_mnist.py`, this version adds:

```text
JSON config
train/sample command-line entry points
checkpoint save/load
resume training
separate model, diffusion, data, trainer modules
smoke test without downloading data
```

It still skips EMA, DDIM, classifier-free guidance, learned variance, and FID evaluation. Those belong in later milestones.

## Smoke Test

Run from this directory:

```powershell
python tests\smoke_test.py --cpu
```

Expected result:

```text
smoke ok
```

## Train

Short CPU run:

```powershell
python train.py --config configs\mnist.json --cpu --max-batches 10 --run-name debug_cpu
```

GPU run:

```powershell
python train.py --config configs\mnist.json --run-name mnist_10ep
```

Outputs are saved under:

```text
runs/mnist/<run_name>/
```

## Sample From Checkpoint

```powershell
python sample.py --checkpoint runs\mnist\mnist_10ep\last.pt --num-samples 16
```

By default this writes:

```text
runs/mnist/mnist_10ep/samples_from_checkpoint.png
```

## File Map

| File | Role |
|---|---|
| `ddpm_project/model.py` | Tiny U-Net noise predictor |
| `ddpm_project/diffusion.py` | forward noising and reverse sampling |
| `ddpm_project/data.py` | MNIST DataLoader |
| `ddpm_project/checkpoint.py` | checkpoint save/load |
| `ddpm_project/trainer.py` | training loop |
| `train.py` | training CLI |
| `sample.py` | sampling CLI |
| `tests/smoke_test.py` | random tensor verification |

