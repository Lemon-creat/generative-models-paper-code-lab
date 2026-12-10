> **2026-12-10 — Thesis workspace consolidation.** Thesis-related work now uses [Lemon-creat/bishe](https://github.com/Lemon-creat/bishe), branch `main` (private; authorized access required). A complete snapshot of these 26 files is maintained under `learning/generative-models/` there, with source commit and file hashes recorded. This public repository retains its existing learning materials and history. For thesis continuation, use the consolidated workspace; the original tutorial follows below.

# Generative Models Paper-to-Code Lab

This is a personal paper-to-code learning repository for generative models.

The goal is not to collect polished production code first. The goal is to build a repeatable workflow:

```text
read a paper
-> understand the core equations
-> write a minimal hand-written implementation
-> build a more research-repo-like version
-> align paper formulas, our code, and mature GitHub implementations
```

## Current Papers

| Paper | Status | Focus |
|---|---|---|
| DDPM | In progress | diffusion basics, noise prediction, reverse sampling, U-Net |

## Repository Structure

```text
papers/
  ddpm/
    notes/       # Chinese Obsidian-friendly lecture notes
    handwrite/   # minimal code intended to be typed by hand
    project/     # research-repo-style implementation, to be added
    alignment/   # paper-code-official implementation mapping
```

## Two-Code-Version Rule

Each paper should eventually have two code versions:

1. **Handwrite version**

   A small implementation for learning. It should be short enough to type by hand and direct enough to map each line back to the paper equations.

2. **Project version**

   A cleaner research-code implementation with configs, checkpoints, sampling scripts, tests, and room for experiments.

## References To Learn From

This repository borrows the learning style from projects such as:

- labml.ai annotated paper implementations: https://github.com/labmlai/annotated_deep_learning_paper_implementations
- The Annotated Transformer: https://nlp.seas.harvard.edu/annotated-transformer/
- CleanRL single-file implementation style: https://github.com/vwxyzjn/cleanrl

The focus here is narrower: generative models, Chinese notes, and a handwrite-to-project progression.

## License

This repository is for personal learning. Code and notes will be organized and licensed more carefully as the repository matures.

