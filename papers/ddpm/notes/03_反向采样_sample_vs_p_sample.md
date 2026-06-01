# 03 反向采样：`sample()` vs `p_sample()`

本章目标：看懂 DDPM 生成图片时，代码怎样从一张纯噪声图 `x_T` 一步步变成图片 `x_0`。

---

## 1. 这段代码解决什么问题？

训练时，我们做的是：

```text
x_0 -> 加噪 -> x_t
模型学习从 x_t 里预测噪声 epsilon
```

采样时，方向反过来：

```text
x_T -> 去一点噪 -> x_{T-1} -> ... -> x_0
```

注意：采样不是一次生成干净图片，而是循环很多步，每一步只从 `x_t` 得到 `x_{t-1}`。

---

## 2. 论文公式

最经典 DDPM 的模型输出是噪声：

$$
\epsilon_\theta(x_t,t)
$$

有了预测噪声之后，可以估计上一步的均值：

$$
\mu_\theta(x_t,t)
=
\frac{1}{\sqrt{\alpha_t}}
\left(
x_t -
\frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}
\epsilon_\theta(x_t,t)
\right)
$$

然后采样：

$$
x_{t-1}
=
\mu_\theta(x_t,t)
+ \sqrt{\beta_t}z
$$

其中：

$$
z \sim \mathcal{N}(0,I)
$$

最后一步通常不再加随机噪声：

$$
z = 0,\quad t=1
$$

把上面两步合在一起，就是极简实现里常见的采样公式：

$$
x_{t-1}
=
\frac{1}{\sqrt{\alpha_t}}
\left(
x_t -
\frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}
\epsilon_\theta(x_t,t)
\right)
+ \sqrt{\beta_t}z
$$

---

## 3. 符号解释

| 论文符号 | 代码变量 | 含义 |
|---|---|---|
| $x_t$ | `x` | 当前 timestep 的带噪图片 |
| $x_{t-1}$ | 新的 `x` | 去了一步噪之后的图片 |
| $\epsilon_\theta(x_t,t)$ | `predicted_noise` / `model_output` | 模型预测出来的噪声 |
| $\alpha_t$ | `alpha[t]` | 当前这一步保留多少信号 |
| $\bar{\alpha}_t$ | `alpha_hat[t]` / `alphas_cumprod[t]` | 从第 0 步到第 t 步累计保留多少信号 |
| $\beta_t$ | `beta[t]` | 当前这一步的噪声强度 |
| $z$ | `noise` | 采样时额外加入的随机噪声 |
| $\mu_\theta$ | `model_mean` / `pred_prev_sample` | 反向分布的均值 |

---

## 4. 极简实现：`sample()`

极简 DDPM 代码里的采样主干通常长这样：

```python
model.eval()

with torch.no_grad():
    x = torch.randn((n, 3, img_size, img_size)).to(device)

    for i in reversed(range(1, noise_steps)):
        t = (torch.ones(n) * i).long().to(device)

        predicted_noise = model(x, t)

        alpha = self.alpha[t][:, None, None, None]
        alpha_hat = self.alpha_hat[t][:, None, None, None]
        beta = self.beta[t][:, None, None, None]

        if i > 1:
            noise = torch.randn_like(x)
        else:
            noise = torch.zeros_like(x)

        x = 1 / torch.sqrt(alpha) * (
            x - ((1 - alpha) / torch.sqrt(1 - alpha_hat)) * predicted_noise
        ) + torch.sqrt(beta) * noise

model.train()

x = (x.clamp(-1, 1) + 1) / 2
x = (x * 255).type(torch.uint8)
```

这段代码就是在做：

```text
先从纯噪声 x_T 开始
然后从大 timestep 到小 timestep 倒着循环
每一轮让模型预测当前 x_t 里有多少噪声
再根据公式得到 x_{t-1}
最后把 [-1, 1] 的图片值转回 [0, 255]
```

---

## 5. 逐行解释

### 5.1 `model.eval()`

把模型切到推理模式。

这会影响一些层，比如：

```text
Dropout：训练时随机丢神经元，推理时不丢。
BatchNorm：训练时用当前 batch 统计量，推理时用训练期间保存的统计量。
```

DDPM 的 U-Net 里不一定都有这些层，但采样时统一写 `model.eval()` 是正确习惯。

---

### 5.2 `with torch.no_grad():`

告诉 PyTorch：

```text
这段代码只做推理，不需要记录计算图，也不需要计算梯度。
```

好处：

```text
省显存
速度更快
不会误把采样过程当成训练
```

采样时不会调用：

```python
loss.backward()
optimizer.step()
```

所以不需要梯度。

---

### 5.3 `x = torch.randn((n, 3, img_size, img_size)).to(device)`

生成初始纯噪声图。

如果：

```text
n = 16
img_size = 64
```

那么：

```text
x.shape = [16, 3, 64, 64]
```

含义：

```text
16 张图
3 个颜色通道
64 x 64 分辨率
```

为什么从噪声开始？

因为 DDPM 的正向过程最后会把图片变成接近标准高斯噪声：

$$
x_T \approx \mathcal{N}(0,I)
$$

所以反向生成时，就从：

$$
x_T \sim \mathcal{N}(0,I)
$$

开始。

---

### 5.4 `for i in reversed(range(1, noise_steps)):`

假设：

```text
noise_steps = 1000
```

那么：

```python
range(1, 1000)
```

得到：

```text
1, 2, 3, ..., 999
```

加上：

```python
reversed(...)
```

就变成：

```text
999, 998, 997, ..., 1
```

这正好对应反向扩散：

$$
x_{999} \rightarrow x_{998} \rightarrow \cdots \rightarrow x_1 \rightarrow x_0
$$

---

### 5.5 `t = (torch.ones(n) * i).long().to(device)`

假设：

```text
n = 4
i = 999
```

那么：

```python
torch.ones(n)
```

得到：

```text
[1, 1, 1, 1]
```

乘以 `i`：

```text
[999, 999, 999, 999]
```

`.long()` 把它变成整数张量，因为 timestep 要作为索引使用。

最终：

```text
t.shape = [4]
t = [999, 999, 999, 999]
```

为什么 batch 里每张图用同一个 `i`？

因为采样循环当前正在处理第 `i` 个 timestep。batch 里的所有图都同时从 `x_i` 走到 `x_{i-1}`。

---

### 5.6 `predicted_noise = model(x, t)`

论文写法：

$$
\epsilon_\theta(x_t,t)
$$

代码写法：

```python
predicted_noise = model(x, t)
```

含义：

```text
当前图片 x 还是带噪的。
模型根据 x 和 timestep t，预测里面的噪声成分。
```

shape 不变：

```text
x.shape = [B, 3, H, W]
predicted_noise.shape = [B, 3, H, W]
```

为什么输出 shape 和图片一样？

因为模型预测的是每个像素、每个通道上的噪声值。

---

### 5.7 `alpha = self.alpha[t][:, None, None, None]`

如果：

```text
self.alpha.shape = [1000]
t.shape = [B]
```

那么：

```python
self.alpha[t]
```

得到：

```text
[B]
```

再加：

```python
[:, None, None, None]
```

变成：

```text
[B, 1, 1, 1]
```

这样才能和图片：

```text
x.shape = [B, 3, H, W]
```

做广播相乘。

同理：

```python
alpha_hat = self.alpha_hat[t][:, None, None, None]
beta = self.beta[t][:, None, None, None]
```

也都是为了变成 `[B, 1, 1, 1]`。

---

### 5.8 `if i > 1: noise = torch.randn_like(x)`

采样公式里有随机项：

$$
\sqrt{\beta_t}z
$$

所以大多数步骤要加随机噪声：

```python
noise = torch.randn_like(x)
```

含义：

```text
生成一个和 x shape 一样的标准高斯噪声。
```

最后一步不加噪声：

```python
noise = torch.zeros_like(x)
```

因为从 `x_1` 到 `x_0` 时，我们希望得到最终图片，而不是再随机扰动一次。

---

### 5.9 最核心更新公式

代码：

```python
x = 1 / torch.sqrt(alpha) * (
    x - ((1 - alpha) / torch.sqrt(1 - alpha_hat)) * predicted_noise
) + torch.sqrt(beta) * noise
```

对应公式：

$$
x_{t-1}
=
\frac{1}{\sqrt{\alpha_t}}
\left(
x_t -
\frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}
\epsilon_\theta(x_t,t)
\right)
+ \sqrt{\beta_t}z
$$

拆开看：

```python
((1 - alpha) / torch.sqrt(1 - alpha_hat)) * predicted_noise
```

含义：

```text
根据当前 timestep 的噪声强度，把模型预测的噪声换算成应该扣掉的量。
```

然后：

```python
x - ...
```

含义：

```text
从当前带噪图里减掉一部分预测噪声。
```

再乘：

```python
1 / torch.sqrt(alpha)
```

含义：

```text
补偿当前这一步的信号缩放。
```

最后：

```python
+ torch.sqrt(beta) * noise
```

含义：

```text
按照 DDPM 的反向分布采样，不是只取均值。
```

---

## 6. `clamp` 和 `uint8`

训练时图片通常会被归一化到：

```text
[-1, 1]
```

采样结束后：

```python
x = (x.clamp(-1, 1) + 1) / 2
```

分两步：

```text
clamp(-1, 1)：把超出范围的值截断到 [-1, 1]
+ 1：把范围从 [-1, 1] 变成 [0, 2]
/ 2：把范围变成 [0, 1]
```

然后：

```python
x = (x * 255).type(torch.uint8)
```

把图片变成常见图像格式：

```text
[0, 255] 的整数像素
```

---

## 7. Shape 变化

假设：

```text
B = 16
C = 3
H = W = 64
```

| 变量 | shape | 含义 |
|---|---:|---|
| `x` 初始值 | `[16, 3, 64, 64]` | 纯噪声 $x_T$ |
| `t` | `[16]` | 当前 batch 的 timestep |
| `predicted_noise` | `[16, 3, 64, 64]` | 模型预测噪声 |
| `alpha` | `[16, 1, 1, 1]` | 当前步 $\alpha_t$ |
| `alpha_hat` | `[16, 1, 1, 1]` | 当前步 $\bar{\alpha}_t$ |
| `beta` | `[16, 1, 1, 1]` | 当前步 $\beta_t$ |
| `noise` | `[16, 3, 64, 64]` | 采样随机噪声 $z$ |
| 更新后的 `x` | `[16, 3, 64, 64]` | 下一步 $x_{t-1}$ |

---

## 8. OpenAI 官方实现对照

本地文件：

```text
source/openai__improved-diffusion/improved_diffusion/gaussian_diffusion.py
```

极简代码和 OpenAI 代码的对应关系：

| 极简实现 | OpenAI 官方实现 | 含义 |
|---|---|---|
| `sample()` | `p_sample_loop()` | 完整反向采样循环 |
| `for i in reversed(...)` | `p_sample_loop_progressive()` 里的 `indices = list(range(...))[::-1]` | 从大 timestep 倒着走 |
| `predicted_noise = model(x, t)` | `p_mean_variance()` 里的 `model(x, self._scale_timesteps(t), ...)` | 调用模型预测 |
| 手写更新公式 | `p_mean_variance()` + `p_sample()` | 计算均值，再采样 |
| `torch.randn_like(x)` | `noise = th.randn_like(x)` | 采样随机噪声 |
| `if i > 1` | `nonzero_mask = (t != 0)` | 最后一步不加噪声 |

OpenAI 的 `p_sample()` 核心是：

```python
out = self.p_mean_variance(model, x, t, ...)
noise = th.randn_like(x)
nonzero_mask = (t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))
sample = out["mean"] + nonzero_mask * th.exp(0.5 * out["log_variance"]) * noise
```

这对应：

$$
x_{t-1}
=
\mu_\theta(x_t,t)
+ \sigma_t z
$$

其中：

```text
out["mean"] = mu_theta
exp(0.5 * log_variance) = sigma_t
noise = z
```

---

## 9. diffusers 对照

本地文件：

```text
source/huggingface__diffusers/src/diffusers/schedulers/scheduling_ddpm.py
```

对应函数：

```text
DDPMScheduler.step()
```

diffusers 的接口通常是：

```python
model_output = model(sample, timestep).sample
sample = scheduler.step(model_output, timestep, sample).prev_sample
```

概念对应：

| diffusers 变量 | DDPM 符号 | 含义 |
|---|---|---|
| `sample` | $x_t$ | 当前带噪图 |
| `model_output` | $\epsilon_\theta(x_t,t)$ | 模型预测噪声 |
| `pred_original_sample` | $\hat{x}_0$ | 根据预测噪声反推的干净图 |
| `pred_prev_sample` / `prev_sample` | $x_{t-1}$ | 去一步噪后的图 |

如果 `prediction_type == "epsilon"`，diffusers 会先做：

$$
\hat{x}_0
=
\frac{x_t - \sqrt{1-\bar{\alpha}_t}\epsilon_\theta(x_t,t)}
{\sqrt{\bar{\alpha}_t}}
$$

然后根据 $\hat{x}_0$ 和 $x_t$ 计算 $x_{t-1}$。

这和极简实现的写法不同，但数学上是同一件事：用模型预测的噪声推动反向去噪。

---

## 10. 你需要手写的最小版本

先不要追求工程完整性。你应该能不看代码写出：

```python
def sample(self, model, n):
    model.eval()

    with torch.no_grad():
        x = torch.randn((n, 3, self.img_size, self.img_size)).to(self.device)

        for i in reversed(range(1, self.noise_steps)):
            t = (torch.ones(n) * i).long().to(self.device)
            predicted_noise = model(x, t)

            alpha = self.alpha[t][:, None, None, None]
            alpha_hat = self.alpha_hat[t][:, None, None, None]
            beta = self.beta[t][:, None, None, None]

            if i > 1:
                noise = torch.randn_like(x)
            else:
                noise = torch.zeros_like(x)

            x = 1 / torch.sqrt(alpha) * (
                x - ((1 - alpha) / torch.sqrt(1 - alpha_hat)) * predicted_noise
            ) + torch.sqrt(beta) * noise

    model.train()
    return x
```

第一遍手写时，只要求：

```text
能跑通 shape
能解释每一行变量对应哪个公式符号
先不要求生成质量
```

---

## 11. 自测问题

1. 为什么采样从 `torch.randn` 开始？
2. 为什么采样循环要 `reversed(range(...))`？
3. `predicted_noise = model(x, t)` 里的 `x` 是干净图片吗？
4. `alpha[t][:, None, None, None]` 为什么要加三个 `None`？
5. 为什么最后一步不再加 `torch.randn_like(x)`？
6. `model.eval()` 和 `torch.no_grad()` 分别解决什么问题？
7. 极简实现里的 `x` 在循环中依次代表什么？
8. OpenAI 代码里 `p_sample()` 和 `p_sample_loop()` 谁负责单步，谁负责循环？

---

## 12. 本章最重要的一句话

DDPM 采样不是模型一次输出图片，而是模型每一步预测当前图片里的噪声，再用公式把 `x_t` 更新成 `x_{t-1}`，重复很多次直到得到 `x_0`。

