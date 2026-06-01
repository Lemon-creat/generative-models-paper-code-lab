# 06 最小手写 DDPM：从看懂到自己敲一遍

本章目标：把前面几章连起来，明确你第一遍应该自己手写哪些代码，以及每段代码对应 DDPM 的哪个公式。

---

## 1. 第一遍手写的目标

第一遍不要追求：

```text
生成质量很高
训练速度很快
支持条件生成
支持 EMA
支持 DDIM
支持 learned variance
支持分布式训练
```

第一遍只追求：

```text
能跑通 DDPM 最小闭环。
能解释每个变量 shape。
能解释每行核心代码对应哪个公式。
能从纯噪声采样出图片张量。
```

最小闭环是：

```text
准备 beta/alpha/alpha_hat
正向加噪 noise_images
随机采样 timestep
U-Net 预测噪声
MSE 训练
反向采样 sample
```

---

## 2. 文件建议

建议你新建一个最小项目：

```text
learning_projects/03_ddpm_code_reading/minimal_ddpm/
```

里面先放：

```text
diffusion.py
unet.py
train.py
sample.py
```

第一遍也可以只写一个文件：

```text
minimal_ddpm.py
```

但我更建议拆开，因为后面方便对照官方实现。

---

## 3. 最小代码结构

你最终要能写出这个结构：

```python
class Diffusion:
    def __init__(self, noise_steps, beta_start, beta_end, img_size, device):
        self.noise_steps = noise_steps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.img_size = img_size
        self.device = device

        self.beta = self.prepare_noise_schedule().to(device)
        self.alpha = 1.0 - self.beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)

    def prepare_noise_schedule(self):
        return torch.linspace(self.beta_start, self.beta_end, self.noise_steps)

    def noise_images(self, x, t):
        noise = torch.randn_like(x)
        sqrt_alpha_hat = torch.sqrt(self.alpha_hat[t])[:, None, None, None]
        sqrt_one_minus_alpha_hat = torch.sqrt(1 - self.alpha_hat[t])[:, None, None, None]
        x_t = sqrt_alpha_hat * x + sqrt_one_minus_alpha_hat * noise
        return x_t, noise

    def sample_timesteps(self, n):
        return torch.randint(low=1, high=self.noise_steps, size=(n,))

    def sample(self, model, n):
        ...
```

这一个类对应 DDPM 的核心数学过程。

---

## 4. 第一步：噪声时间表

代码：

```python
self.beta = self.prepare_noise_schedule().to(device)
self.alpha = 1.0 - self.beta
self.alpha_hat = torch.cumprod(self.alpha, dim=0)
```

对应公式：

$$
\alpha_t = 1-\beta_t
$$

$$
\bar{\alpha}_t = \prod_{s=1}^{t}\alpha_s
$$

你要能解释：

```text
beta：每一步加多少噪声
alpha：每一步保留多少原信号
alpha_hat：从第 1 步累计到第 t 步，总共保留多少原信号
```

第一遍手写时，直接用线性 beta schedule：

```python
torch.linspace(1e-4, 0.02, 1000)
```

不要一开始就搞 cosine schedule。

---

## 5. 第二步：正向加噪

代码：

```python
def noise_images(self, x, t):
    noise = torch.randn_like(x)
    sqrt_alpha_hat = torch.sqrt(self.alpha_hat[t])[:, None, None, None]
    sqrt_one_minus_alpha_hat = torch.sqrt(1 - self.alpha_hat[t])[:, None, None, None]
    x_t = sqrt_alpha_hat * x + sqrt_one_minus_alpha_hat * noise
    return x_t, noise
```

对应公式：

$$
x_t
=
\sqrt{\bar{\alpha}_t}x_0
+
\sqrt{1-\bar{\alpha}_t}\epsilon
$$

其中：

$$
\epsilon \sim \mathcal{N}(0,I)
$$

第一遍你要反复确认：

```text
x 是 x_0
noise 是 epsilon
x_t 是加噪后的图片
```

shape：

```text
x.shape = [B, C, H, W]
t.shape = [B]
noise.shape = [B, C, H, W]
x_t.shape = [B, C, H, W]
sqrt_alpha_hat.shape = [B, 1, 1, 1]
```

---

## 6. 第三步：随机采样 timestep

代码：

```python
def sample_timesteps(self, n):
    return torch.randint(low=1, high=self.noise_steps, size=(n,))
```

含义：

```text
一个 batch 里，每张图随机选一个 timestep。
```

如果：

```text
n = 8
noise_steps = 1000
```

可能得到：

```text
[17, 882, 341, 2, 745, 991, 56, 430]
```

这样模型在一个 batch 里能同时学习不同噪声强度。

---

## 7. 第四步：训练一步

最小训练 step：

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

对应训练目标：

$$
L_{\mathrm{simple}}
=
\mathbb{E}_{x_0,t,\epsilon}
\left[
\|\epsilon-\epsilon_\theta(x_t,t)\|^2
\right]
$$

变量对应：

| 代码变量 | 论文符号 | 含义 |
|---|---|---|
| `images` | $x_0$ | 干净图片 |
| `t` | $t$ | timestep |
| `noise` | $\epsilon$ | 真实噪声 |
| `x_t` | $x_t$ | 加噪图片 |
| `predicted_noise` | $\epsilon_\theta(x_t,t)$ | 模型预测噪声 |
| `loss` | $L_{\mathrm{simple}}$ | 噪声预测误差 |

---

## 8. 第五步：反向采样

代码骨架：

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

采样主线：

```text
x 初始是纯噪声 x_T
每一轮预测噪声 epsilon_theta
每一轮根据公式得到上一步 x_{t-1}
循环结束得到近似 x_0
```

---

## 9. 第六步：最小 U-Net

第一遍的 U-Net 不用完全复刻论文或 OpenAI 官方实现。

最低要求：

```text
输入 [B, C, H, W]
接收 timestep [B]
输出 [B, C, H, W]
```

你可以先写：

```python
class TinyUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, time_dim=256):
        super().__init__()
        self.time_dim = time_dim
        self.inc = DoubleConv(in_channels, 64)
        self.down1 = Down(64, 128, time_dim)
        self.down2 = Down(128, 256, time_dim)
        self.up1 = Up(256 + 128, 128, time_dim)
        self.up2 = Up(128 + 64, 64, time_dim)
        self.outc = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x, t):
        t = timestep_embedding(t, self.time_dim, x.device)

        x1 = self.inc(x)
        x2 = self.down1(x1, t)
        x3 = self.down2(x2, t)
        x = self.up1(x3, x2, t)
        x = self.up2(x, x1, t)
        return self.outc(x)
```

这不是最强 U-Net，但足够帮你理解 DDPM 主线。

---

## 10. 最小训练脚本骨架

```python
device = "cuda" if torch.cuda.is_available() else "cpu"

model = TinyUNet(in_channels=3, out_channels=3).to(device)
diffusion = Diffusion(
    noise_steps=1000,
    beta_start=1e-4,
    beta_end=0.02,
    img_size=64,
    device=device,
)

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
mse = torch.nn.MSELoss()

for epoch in range(num_epochs):
    for images, _ in dataloader:
        images = images.to(device)

        t = diffusion.sample_timesteps(images.shape[0]).to(device)
        x_t, noise = diffusion.noise_images(images, t)

        predicted_noise = model(x_t, t)
        loss = mse(noise, predicted_noise)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(epoch, loss.item())
```

这一段就是 DDPM 训练的最小闭环。

---

## 11. 最小采样脚本骨架

```python
model.load_state_dict(torch.load("model.pt", map_location=device))
model.to(device)

samples = diffusion.sample(model, n=16)

samples = (samples.clamp(-1, 1) + 1) / 2
samples = (samples * 255).type(torch.uint8)
```

注意：

```text
训练要 optimizer。
推理不需要 optimizer。
推理只需要模型参数和 diffusion schedule。
```

---

## 12. 和 OpenAI 官方实现的对应关系

| 你手写的最小函数 | OpenAI 官方函数 | 文件 |
|---|---|---|
| `prepare_noise_schedule()` | `get_named_beta_schedule()` | `gaussian_diffusion.py` |
| `noise_images()` | `q_sample()` | `gaussian_diffusion.py` |
| 训练 step | `training_losses()` | `gaussian_diffusion.py` |
| `sample()` 单步公式 | `p_mean_variance()` + `p_sample()` | `gaussian_diffusion.py` |
| `sample()` 循环 | `p_sample_loop()` | `gaussian_diffusion.py` |
| `timestep_embedding()` | `timestep_embedding()` | `nn.py` |
| `TinyUNet.forward()` | `UNetModel.forward()` | `unet.py` |

你读官方代码时不要一上来逐行硬啃。先用这张表定位：

```text
我现在读的是最小实现里的哪一块？
它在官方实现里扩展成了什么？
```

---

## 13. 和 diffusers 的对应关系

| 你手写的东西 | diffusers 里的东西 | 含义 |
|---|---|---|
| `beta/alpha/alpha_hat` | `DDPMScheduler.betas/alphas/alphas_cumprod` | 噪声时间表 |
| `noise_images()` | `DDPMScheduler.add_noise()` | 正向加噪 |
| `sample()` 里的单步更新 | `DDPMScheduler.step()` | 从 $x_t$ 到 $x_{t-1}$ |
| `for i in reversed(...)` | pipeline 里的 denoising loop | 反向采样循环 |
| `model(x_t, t)` | `unet(sample, timestep)` | 噪声预测模型 |

diffusers 把 DDPM 分成两个角色：

```text
scheduler：管公式和时间步。
model：管预测噪声。
```

你手写最小版时，这两个角色暂时都在自己的代码里，更容易理解。

---

## 14. 第一遍不要碰的内容

先不要碰：

```text
learned variance
hybrid loss
VLB / KL loss
EMA
DDIM
classifier-free guidance
text conditioning
latent diffusion
fp16
distributed training
gradient checkpointing
```

这些都重要，但不是第一遍手写 DDPM 的核心。

第一遍核心只有一句：

```text
加噪训练噪声预测器，再用噪声预测器反向去噪。
```

---

## 15. 最小验收标准

你手写完之后，至少要通过这些检查：

1. `noise_images(images, t)` 输出的 `x_t` 和 `noise` shape 都等于 `images.shape`。
2. `model(x_t, t)` 输出 shape 等于 `x_t.shape`。
3. `loss = mse(noise, predicted_noise)` 可以正常反向传播。
4. `sample(model, n)` 输出 shape 是 `[n, 3, img_size, img_size]`。
5. 采样循环里没有梯度计算。
6. 所有张量在同一个 device 上。
7. 训练时图片范围和采样后图片范围处理一致。

---

## 16. 常见错误

### 16.1 忘记 `[:, None, None, None]`

错误现象：

```text
shape broadcast 报错，或者系数没有按 batch 正确作用到图片。
```

应该写：

```python
sqrt_alpha_hat = torch.sqrt(self.alpha_hat[t])[:, None, None, None]
```

---

### 16.2 `t` 没有 `.long()`

如果要用 `t` 索引数组：

```python
self.alpha[t]
```

`t` 应该是整数类型。

采样时写：

```python
t = (torch.ones(n) * i).long().to(device)
```

---

### 16.3 忘记把 `t` 放到 device

如果模型和图片在 GPU，但 `t` 在 CPU，可能报 device mismatch。

正确：

```python
t = diffusion.sample_timesteps(images.shape[0]).to(device)
```

---

### 16.4 U-Net 输出通道数不等于输入通道数

如果 RGB 图片输入是 3 通道，噪声也是 3 通道。

所以输出通道应该是：

```text
out_channels = 3
```

否则：

```python
mse(noise, predicted_noise)
```

会 shape 不匹配。

---

### 16.5 图片归一化范围不一致

很多 DDPM 训练图片范围是：

```text
[-1, 1]
```

如果你的数据还在：

```text
[0, 1]
```

采样和可视化会混乱。

第一遍建议统一：

```python
transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
```

这会把 `[0, 1]` 变到 `[-1, 1]`。

---

## 17. 你的手写顺序

建议按这个顺序敲，不要跳：

1. 只写 `Diffusion.__init__()` 和 `prepare_noise_schedule()`，打印 `beta/alpha/alpha_hat.shape`。
2. 写 `noise_images()`，用假图片测试 shape。
3. 写 `sample_timesteps()`，确认输出 `[B]`。
4. 写 `timestep_embedding()`，确认输出 `[B, dim]`。
5. 写最小 U-Net，确认 `model(x, t).shape == x.shape`。
6. 写一个 batch 的 training step，确认 loss 能下降或至少能 backward。
7. 写 `sample()`，确认能跑完整反向循环。
8. 接入真实小数据集，比如 MNIST 或 CIFAR-10。

---

## 18. 每敲完一段都问自己的问题

```text
这个变量对应论文里的哪个符号？
这个变量的 shape 是多少？
这个变量在 CPU 还是 GPU？
这个变量是 float 还是 long？
这一行是在训练、加噪、预测噪声，还是采样？
```

如果这五个问题都能回答，你就真的在理解代码，而不是只是在抄。

---

## 19. 本章最重要的一句话

最小 DDPM 不复杂：准备噪声表，用闭式公式加噪，训练 U-Net 预测真实噪声，再从纯噪声开始按反向公式一步步采样。

