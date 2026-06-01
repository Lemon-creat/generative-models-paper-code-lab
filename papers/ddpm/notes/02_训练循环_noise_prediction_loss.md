# 02 训练循环：预测噪声的 MSE Loss

本章目标：看懂 DDPM 训练时为什么是下面四行代码：

```python
t = sample_timesteps(batch_size)
x_t, noise = noise_images(images, t)
predicted_noise = model(x_t, t)
loss = mse(noise, predicted_noise)
```

---

## 1. 这段代码解决什么问题

DDPM 训练的核心不是直接让模型生成图片，而是训练模型做一个监督学习任务：

```text
输入：加噪图像 x_t 和 timestep t
标签：真实加入的噪声 epsilon
目标：预测噪声
```

---

## 2. 论文公式

训练目标：

$$
L_{\mathrm{simple}} = \mathbb{E}_{x_0,t,\epsilon}\left[\|\epsilon - \epsilon_\theta(x_t,t)\|^2\right]
$$

其中：

$$
x_t = \sqrt{\bar{\alpha}_t}x_0 + \sqrt{1-\bar{\alpha}_t}\epsilon
$$

读法：

```text
从真实图像 x_0 出发，随机采样 timestep t 和噪声 epsilon。
先构造加噪图像 x_t。
模型 epsilon_theta(x_t, t) 预测噪声。
用真实噪声 epsilon 和预测噪声做平方误差。
```

---

## 3. 极简实现：训练主干

极简实现里，训练循环的核心可以概括成：

```python
images = images.to(device)
t = diffusion.sample_timesteps(images.shape[0]).to(device)
x_t, noise = diffusion.noise_images(images, t)
predicted_noise = model(x_t, t)
loss = mse(noise, predicted_noise)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

---

## 4. 逐行解释

### 4.1 `images = images.to(device)`

把图像移动到模型所在设备。

```text
device 可能是 "cuda" 或 "cpu"。
```

如果模型在 GPU，图像也必须在 GPU。

---

### 4.2 `images.shape[0]`

如果：

```text
images.shape = [32, 3, 64, 64]
```

那么：

```text
images.shape[0] = 32
```

也就是 batch size。

---

### 4.3 `sample_timesteps(images.shape[0])`

极简实现：

```python
def sample_timesteps(n):
    return torch.randint(low=1, high=noise_steps, size=(n,))
```

`torch.randint` 的意思是随机生成整数。

例子：

```python
torch.randint(low=1, high=10, size=(5,))
```

可能得到：

```text
[2, 8, 1, 6, 4]
```

注意：

```text
high 不包含。
```

所以：

```python
torch.randint(low=1, high=1000, size=(32,))
```

会得到 32 个整数，每个在 `[1, 999]`。

为什么每张图采样不同的 `t`？

```text
这样一个 batch 同时训练不同噪声强度。
有些图轻微加噪，有些图接近纯噪声。
模型学会处理所有 timestep。
```

---

### 4.4 `x_t, noise = diffusion.noise_images(images, t)`

这一行调用上一章的正向加噪函数。

对应公式：

$$
x_t = \sqrt{\bar{\alpha}_t}x_0 + \sqrt{1-\bar{\alpha}_t}\epsilon
$$

变量对应：

| 代码变量 | 论文符号 | 含义 |
|---|---|---|
| `images` | $x_0$ | 干净图像 |
| `t` | $t$ | timestep |
| `noise` | $\epsilon$ | 真实加入的噪声 |
| `x_t` | $x_t$ | 加噪图像 |

> [!note] 关键直觉
> `x_t` 是题目，`noise` 是答案。模型看到 `x_t` 和 `t`，要猜出 `noise`。

---

### 4.5 `predicted_noise = model(x_t, t)`

论文写法：

$$
\epsilon_\theta(x_t,t)
$$

代码写法：

```python
predicted_noise = model(x_t, t)
```

含义：

```text
把加噪图像 x_t 和 timestep t 输入 U-Net。
模型输出它认为加进去的噪声。
```

为什么模型需要 `t`？

```text
t 小：图像还比较清楚，只需要去少量噪声。
t 大：图像接近纯噪声，需要处理强噪声。
```

同一张图在不同 timestep 下去噪难度不同，所以模型必须知道当前噪声等级。

---

### 4.6 `loss = mse(noise, predicted_noise)`

`mse` 通常是：

```python
mse = torch.nn.MSELoss()
```

MSE = mean squared error，均方误差。

公式：

$$
\mathrm{MSE}(\epsilon,\epsilon_\theta) = \mathrm{mean}\left((\epsilon-\epsilon_\theta)^2\right)
$$

一个数字例子：

```text
真实噪声 epsilon = 0.8
预测噪声 predicted_noise = 0.5
差值 = 0.3
平方误差 = 0.09
```

对整张图：

```text
对所有 batch、channel、height、width 的误差取平均。
```

---

### 4.7 `optimizer.zero_grad()`

清空上一轮 batch 的梯度。

PyTorch 默认会累积梯度，所以每轮训练前要清空。

---

### 4.8 `loss.backward()`

反向传播。

作用：

```text
计算 loss 对模型每个参数的梯度。
```

注意：

```text
这一步不会更新参数。
```

---

### 4.9 `optimizer.step()`

真正更新模型参数。

简化理解：

$$
\theta \leftarrow \theta - \eta \nabla_\theta L
$$

读法：

```text
参数 = 参数 - 学习率 * 梯度
```

---

## 5. Shape 变化

假设：

```text
B = 32
C = 3
H = W = 64
```

| 变量 | shape | 含义 |
|---|---:|---|
| `images` | `[32, 3, 64, 64]` | 干净图像 $x_0$ |
| `t` | `[32]` | 每张图一个 timestep |
| `noise` | `[32, 3, 64, 64]` | 真实噪声 $\epsilon$ |
| `x_t` | `[32, 3, 64, 64]` | 加噪图像 |
| `predicted_noise` | `[32, 3, 64, 64]` | 模型预测噪声 |
| `loss` | `[]` | 标量 loss |

---

## 6. OpenAI 官方实现对照

本地文件：

```text
source/openai__improved-diffusion/improved_diffusion/gaussian_diffusion.py
```

对应函数：

```text
GaussianDiffusion.training_losses()
```

概念映射：

| 极简实现 | OpenAI 实现 | 含义 |
|---|---|---|
| `images` | `x_start` | 干净图像 |
| `noise_images()` | `q_sample()` | 正向加噪 |
| `x_t` | `x_t` | 加噪图像 |
| `model(x_t, t)` | `model(x_t, self._scale_timesteps(t), **model_kwargs)` | 模型预测 |
| `noise` | `target` when `ModelMeanType.EPSILON` | 真实噪声 |
| `mse(noise, predicted_noise)` | `mean_flat((target - model_output) ** 2)` | MSE loss |

OpenAI 代码支持多种预测目标：

```text
PREVIOUS_X：预测 x_{t-1}
START_X：预测 x_0
EPSILON：预测 epsilon
```

经典 DDPM 主线是：

```text
ModelMeanType.EPSILON
```

也就是：

```text
target = noise
```

---

## 7. diffusers 对照

在 diffusers 中，训练时常见逻辑是：

```text
noise = torch.randn_like(latents)
timesteps = torch.randint(...)
noisy_latents = scheduler.add_noise(latents, noise, timesteps)
model_pred = model(noisy_latents, timesteps, ...)
loss = mse(model_pred, noise)
```

概念映射：

| 极简实现 | diffusers | 含义 |
|---|---|---|
| `images` | `latents` / `original_samples` | 干净图像或 latent |
| `noise_images()` | `scheduler.add_noise()` | 正向加噪 |
| `x_t` | `noisy_latents` | 加噪后的输入 |
| `predicted_noise` | `model_pred` / `noise_pred` | 模型预测 |
| `noise` | `noise` | 真实噪声 target |

---

## 8. 你需要手写的最小版本

```python
def ddpm_training_step(model, diffusion, images, optimizer):
    images = images.to(diffusion.device)
    batch_size = images.shape[0]

    t = diffusion.sample_timesteps(batch_size).to(diffusion.device)
    x_t, noise = diffusion.noise_images(images, t)

    predicted_noise = model(x_t, t)
    loss = torch.nn.functional.mse_loss(predicted_noise, noise)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item()
```

---

## 9. 自测问题

1. 为什么 DDPM 训练时不用图片 label？
2. `sample_timesteps()` 为什么返回 shape `[B]`？
3. `noise_images()` 为什么要同时返回 `x_t` 和 `noise`？
4. `model(x_t, t)` 预测的是什么？
5. 为什么 `predicted_noise.shape` 要等于 `noise.shape`？
6. `MSELoss` 比较的是哪两个东西？
7. `loss.backward()` 和 `optimizer.step()` 分别做什么？
8. OpenAI 的 `training_losses()` 里，经典 DDPM 为什么对应 `ModelMeanType.EPSILON`？

---

## 10. 来源

- 极简实现：`dome272/Diffusion-Models-pytorch` 的 `ddpm.py`
- DeepWiki 对该仓库 DDPM algorithm / noise scheduling 的说明
- 本地 OpenAI 官方实现：`source/openai__improved-diffusion/improved_diffusion/gaussian_diffusion.py`
- 本地 diffusers 实现：`source/huggingface__diffusers/src/diffusers/schedulers/scheduling_ddpm.py`

