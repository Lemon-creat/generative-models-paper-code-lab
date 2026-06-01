# DDPM Paper-To-Code Alignment

This note maps the paper equations to code locations in this repository and to mature implementations.

## Implementations

| Implementation | Role |
|---|---|
| `handwrite/minimal_ddpm_mnist.py` | Minimal code for typing by hand |
| `project/` | Research-repo-style implementation |
| OpenAI improved-diffusion | Official-style reference |
| labml.ai DDPM | Annotated reference implementation |

## Core Mapping

| Concept | Paper notation | Handwrite code | Project code | Reference implementation |
|---|---|---|---|---|
| Noise schedule | $\beta_t$, $\alpha_t$, $\bar{\alpha}_t$ | `Diffusion.prepare_noise_schedule`, `Diffusion.__init__` | `ddpm_project.diffusion.Diffusion.__init__` | OpenAI `get_named_beta_schedule`; labml schedule utilities |
| Forward noising | $q(x_t \mid x_0)$ | `Diffusion.noise_images` | `ddpm_project.diffusion.Diffusion.noise_images` | OpenAI `q_sample` |
| Timestep sampling | $t \sim \mathrm{Uniform}$ | `Diffusion.sample_timesteps` | `ddpm_project.diffusion.Diffusion.sample_timesteps` | Training loop timestep sampling |
| Noise predictor | $\epsilon_\theta(x_t,t)$ | `TinyUNet.forward` | `ddpm_project.model.TinyUNet.forward` | U-Net model |
| Training objective | $\|\epsilon-\epsilon_\theta(x_t,t)\|^2$ | `loss = mse(noise, predicted_noise)` | `ddpm_project.trainer.run_training` | OpenAI `training_losses` |
| Reverse sampling | $p_\theta(x_{t-1}\mid x_t)$ | `Diffusion.sample` | `ddpm_project.diffusion.Diffusion.sample` | OpenAI `p_sample`, `p_sample_loop` |

## Study Notes

The handwrite version intentionally skips:

```text
learned variance
hybrid loss
EMA
DDIM
classifier-free guidance
distributed training
FID evaluation
```

These should be added only after the minimal DDPM path is understood.
