# DDPM Paper-to-Code Study

This folder contains the first complete study target: **Denoising Diffusion Probabilistic Models**.

## What Is Here

```text
notes/
  Obsidian-friendly Chinese lecture notes.

handwrite/
  A minimal MNIST DDPM implementation intended to be typed by hand.

project/
  Placeholder for a research-repo-style DDPM implementation.

alignment/
  Paper formula -> handwrite code -> project code -> mature implementation mapping.
```

## Learning Order

1. Read `notes/00_使用说明与路线.md`.
2. Read `notes/01` to `notes/06` in order.
3. Type `handwrite/minimal_ddpm_mnist.py` by hand.
4. Run the smoke test.
5. Train a short MNIST run.
6. Compare with `alignment/paper_to_code.md`.
7. Run the `project/` version smoke test.

## Minimal Run

Smoke test:

```powershell
python papers\ddpm\handwrite\minimal_ddpm_mnist.py --smoke --cpu
```

Short CPU training:

```powershell
python papers\ddpm\handwrite\minimal_ddpm_mnist.py --epochs 3 --noise-steps 100 --batch-size 64 --run-name mnist_cpu_3ep --cpu
```

GPU training:

```powershell
python papers\ddpm\handwrite\minimal_ddpm_mnist.py --epochs 10 --noise-steps 200 --batch-size 128 --run-name mnist_10ep
```

## Project Version

```powershell
cd papers\ddpm\project
python tests\smoke_test.py --cpu
python train.py --config configs\mnist.json --cpu --max-batches 10 --run-name debug_cpu
```
