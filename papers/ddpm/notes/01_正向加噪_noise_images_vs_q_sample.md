# 01 正向加噪：`noise_images()` vs `q_sample()`

本章目标：看懂 DDPM 训练时如何把干净图像 `x_0` 变成任意时间步的加噪图像 `x_t`。

---

## 1. 这段代码解决什么问题

DDPM 训练时需要构造训练样本：

```text
输入：加噪图像 x_t 和时间步 t
标签：真实加入的噪声 epsilon
```

所以第一步是：

```text
给干净图像 x_0 加噪，得到 x_t
```

---

## 2. 论文公式

正向一步加噪：

$$
q(x_t \mid x_{t-1}) = \mathcal{N}(\sqrt{1-\beta_t}x_{t-1}, \beta_t I)
$$

更常用的一步到任意时刻公式：

$$
x_t = \sqrt{\bar{\alpha}_t}x_0 + \sqrt{1-\bar{\alpha}_t}\epsilon,\quad \epsilon \sim \mathcal{N}(0,I)
$$

---

## 3. 符号解释

| 论文符号 | 读法 | 代码变量 | 含义 |
|---|---|---|---|
| $x_0$ | x zero | `x` / `x_start` | 干净图像 |
| $x_t$ | x t | `x_t` | 第 t 步加噪图像 |
| $\epsilon$ | epsilon | `noise` | 标准高斯噪声 |
| $\beta_t$ | beta t | `beta[t]` | 第 t 步加噪强度 |
| $\alpha_t$ | alpha t | `alpha[t]` | 第 t 步信号保留比例 |
| $\bar{\alpha}_t$ | alpha bar t | `alpha_hat[t]` / `alphas_cumprod[t]` | 到第 t 步累计保留多少原图信号 |

---

## 4. 极简实现：噪声时间表

极简实现中，`Diffusion` 初始化时会准备三个核心数组：

```python
beta = torch.linspace(beta_start, beta_end, noise_steps)
alpha = 1.0 - beta
alpha_hat = torch.cumprod(alpha, dim=0)
```

### 4.1 `torch.linspace` 是什么

```python
torch.linspace(0.1, 0.5, 5)
```

得到：

```text
[0.1, 0.2, 0.3, 0.4, 0.5]
```

意思是：

```text
从 0.1 到 0.5，均匀生成 5 个数。
```

在 DDPM 里：

```text
beta = 每一步的加噪强度表
```

如果：

```text
noise_steps = 1000
beta_start = 1e-4
beta_end = 0.02
```

那么：

```text
beta.shape = [1000]
```

### 4.2 `alpha = 1 - beta`

公式：

$$
\alpha_t = 1 - \beta_t
$$

直觉：

```text
beta_t 越大，这一步加噪越多。
alpha_t 越大，这一步保留原信号越多。
```

### 4.3 `torch.cumprod` 是什么

```python
alpha = torch.tensor([0.9, 0.8, 0.7])
torch.cumprod(alpha, dim=0)
```

得到：

```text
[0.9, 0.72, 0.504]
```

计算过程：

```text
0.9
0.9 * 0.8 = 0.72
0.9 * 0.8 * 0.7 = 0.504
```

所以：

$$
\bar{\alpha}_t = \alpha_1 \alpha_2 \cdots \alpha_t
$$

代码里：

```text
alpha_hat = alpha bar
```

---

## 5. 极简实现：`noise_images()`

极简实现的主逻辑可以写成：

```python
sqrt_alpha_hat = torch.sqrt(alpha_hat[t])[:, None, None, None]
sqrt_one_minus_alpha_hat = torch.sqrt(1 - alpha_hat[t])[:, None, None, None]
noise = torch.randn_like(x)
x_t = sqrt_alpha_hat * x + sqrt_one_minus_alpha_hat * noise
```

对应公式：

$$
x_t = \sqrt{\bar{\alpha}_t}x_0 + \sqrt{1-\bar{\alpha}_t}\epsilon
$$

---

## 6. 基础函数解释

### 6.1 `alpha_hat[t]`

假设：

```text
alpha_hat.shape = [1000]
t = [10, 50, 999]
```

那么：

```python
alpha_hat[t]
```

取出：

```text
[alpha_hat[10], alpha_hat[50], alpha_hat[999]]
```

结果 shape：

```text
[3]
```

含义：

```text
batch 里每张图各自有一个 timestep，所以每张图取自己的 alpha_hat_t。
```

### 6.2 `torch.sqrt`

```python
torch.sqrt(alpha_hat[t])
```

就是：

$$
\sqrt{\bar{\alpha}_t}
$$

```python
torch.sqrt(1 - alpha_hat[t])
```

就是：

$$
\sqrt{1-\bar{\alpha}_t}
$$

### 6.3 `[:, None, None, None]`

如果：

```text
torch.sqrt(alpha_hat[t]).shape = [B]
```

加上：

```python
[:, None, None, None]
```

会变成：

```text
[B, 1, 1, 1]
```

为什么要这样？

因为图像是：

```text
x.shape = [B, C, H, W]
```

系数 `[B]` 不能直接按每张图乘到整张图片上。变成 `[B, 1, 1, 1]` 后，PyTorch 会自动 broadcast 到 `[B, C, H, W]`。

> [!note] 直觉
> 每张图只有一个加噪强度系数，但这个系数要乘到这张图的所有通道和所有像素上。

### 6.4 `torch.randn_like(x)`

```python
noise = torch.randn_like(x)
```

意思是：

```text
生成一个和 x shape 一样的标准高斯噪声。
```

如果：

```text
x.shape = [32, 3, 64, 64]
```

那么：

```text
noise.shape = [32, 3, 64, 64]
```

---

## 7. Shape 变化

假设：

```text
B = 32
C = 3
H = W = 64
noise_steps = 1000
```

| 变量 | shape | 含义 |
|---|---:|---|
| `x` | `[32, 3, 64, 64]` | 干净图像 |
| `t` | `[32]` | 每张图一个 timestep |
| `alpha_hat` | `[1000]` | 每个 timestep 一个累计信号保留比例 |
| `alpha_hat[t]` | `[32]` | 取出 batch 内每张图对应的系数 |
| `sqrt_alpha_hat` | `[32, 1, 1, 1]` | 可 broadcast 的原图系数 |
| `noise` | `[32, 3, 64, 64]` | 真实高斯噪声 |
| `x_t` | `[32, 3, 64, 64]` | 加噪图像 |

---

## 8. OpenAI 官方实现对照

本地文件：

```text
source/openai__improved-diffusion/improved_diffusion/gaussian_diffusion.py
```

极简实现：

```python
x_t = sqrt_alpha_hat * x + sqrt_one_minus_alpha_hat * noise
```

OpenAI 对照函数：

```text
GaussianDiffusion.q_sample()
```

OpenAI 里的变量名：

| 极简实现 | OpenAI 实现 | 含义 |
|---|---|---|
| `x` | `x_start` | 干净图像 $x_0$ |
| `alpha_hat` | `alphas_cumprod` | $\bar{\alpha}_t$ |
| `sqrt_alpha_hat` | `sqrt_alphas_cumprod` | $\sqrt{\bar{\alpha}_t}$ |
| `sqrt_one_minus_alpha_hat` | `sqrt_one_minus_alphas_cumprod` | $\sqrt{1-\bar{\alpha}_t}$ |
| `noise` | `noise` | $\epsilon$ |
| `noise_images()` | `q_sample()` | 正向加噪 |

OpenAI 还多了一个辅助函数：

```text
_extract_into_tensor()
```

它和极简实现里的：

```python
alpha_hat[t][:, None, None, None]
```

作用类似：按 timestep 取出系数，并扩展到可以和图像相乘的 shape。

---

## 9. diffusers 对照

本地文件：

```text
source/huggingface__diffusers/src/diffusers/schedulers/scheduling_ddpm.py
```

对应函数：

```text
DDPMScheduler.add_noise()
```

作用：

```text
训练时把 original_samples 加噪成 noisy_samples。
```

概念上对应：

```text
极简实现 noise_images()
OpenAI q_sample()
diffusers add_noise()
```

---

## 10. 你需要手写的最小版本

先不写完整模型，只手写正向加噪：

```python
import torch

def make_schedule(noise_steps=1000, beta_start=1e-4, beta_end=0.02, device="cpu"):
    beta = torch.linspace(beta_start, beta_end, noise_steps, device=device)
    alpha = 1.0 - beta
    alpha_hat = torch.cumprod(alpha, dim=0)
    return beta, alpha, alpha_hat

def noise_images(x0, t, alpha_hat):
    noise = torch.randn_like(x0)
    sqrt_alpha_hat = torch.sqrt(alpha_hat[t])[:, None, None, None]
    sqrt_one_minus_alpha_hat = torch.sqrt(1.0 - alpha_hat[t])[:, None, None, None]
    xt = sqrt_alpha_hat * x0 + sqrt_one_minus_alpha_hat * noise
    return xt, noise
```

---

## 11. 自测问题

1. `beta` 是什么？
2. `alpha = 1 - beta` 表示什么？
3. `alpha_hat = torch.cumprod(alpha, dim=0)` 为什么是累计保留信号？
4. 为什么 `t.shape = [B]`？
5. `alpha_hat[t]` 得到什么？
6. `[:, None, None, None]` 为什么必要？
7. `noise_images()` 为什么返回两个东西：`x_t` 和 `noise`？
8. 极简实现的 `noise_images()`、OpenAI 的 `q_sample()`、diffusers 的 `add_noise()` 是不是同一个概念？

---

## 12. 来源

- 极简实现：`dome272/Diffusion-Models-pytorch` 的 `ddpm.py`
- DeepWiki 对该仓库 noise scheduling 的说明
- 本地 OpenAI 官方实现：`source/openai__improved-diffusion/improved_diffusion/gaussian_diffusion.py`
- 本地 diffusers 实现：`source/huggingface__diffusers/src/diffusers/schedulers/scheduling_ddpm.py`

