# 最小 DDPM 手敲顺序

这一版代码是给你第一遍手敲用的，不追求工程完整，只追求把 DDPM 主线跑通。

代码文件：

```text
minimal_ddpm_mnist.py
```

数据集：

```text
MNIST
```

选择 MNIST 的原因：

```text
1 通道，比 RGB 简单。
28x28，比 CIFAR-10 更快。
下载小，第一遍调试成本低。
```

---

## 1. 先跑 smoke test

先不要下载数据集，先用随机张量验证代码结构。

在项目根目录运行：

```powershell
python learning_projects\03_ddpm_code_reading\minimal_ddpm_handwrite\minimal_ddpm_mnist.py --smoke
```

如果你使用指定 conda 环境，可以运行：

```powershell
D:\anaconda\envs\jqxx\python.exe learning_projects\03_ddpm_code_reading\minimal_ddpm_handwrite\minimal_ddpm_mnist.py --smoke
```

你应该看到类似输出：

```text
images.shape          = (4, 1, 28, 28)
t.shape               = (4,)
x_t.shape             = (4, 1, 28, 28)
noise.shape           = (4, 1, 28, 28)
predicted_noise.shape = (4, 1, 28, 28)
samples.shape         = (4, 1, 28, 28)
```

这说明：

```text
正向加噪能跑。
U-Net 输入输出 shape 对。
loss.backward() 能跑。
反向采样能跑。
```

---

## 2. 手敲顺序

不要从头到尾机械抄。按这个顺序敲，每敲完一段都运行一次 `--smoke`。

### 第 1 段：imports、`set_seed`

先敲：

```text
import
set_seed()
```

这一步没有 DDPM 原理，只是准备运行环境。

---

### 第 2 段：`timestep_embedding`

敲：

```python
def timestep_embedding(timesteps, dim):
    ...
```

你要能解释：

```text
输入 timesteps.shape = [B]
输出 emb.shape = [B, dim]
```

对应讲义：

```text
04_timestep_embedding为什么需要t.md
```

---

### 第 3 段：U-Net 基础模块

按顺序敲：

```text
DoubleConv
Down
Up
TinyUNet
```

敲完后重点检查：

```text
model(x, t).shape == x.shape
```

对 MNIST 来说：

```text
x.shape = [B, 1, 28, 28]
model(x, t).shape = [B, 1, 28, 28]
```

对应讲义：

```text
05_UNet噪声预测器.md
```

---

### 第 4 段：`Diffusion.__init__`

敲：

```python
self.beta = self.prepare_noise_schedule().to(self.device)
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
beta 是每一步加噪强度。
alpha 是每一步保留信号比例。
alpha_hat 是累计保留信号比例。
```

---

### 第 5 段：`noise_images`

敲：

```python
def noise_images(self, x_start, timesteps):
    ...
```

对应公式：

$$
x_t
=
\sqrt{\bar{\alpha}_t}x_0
+
\sqrt{1-\bar{\alpha}_t}\epsilon
$$

你要能解释：

```text
x_start 是 x_0。
noise 是 epsilon。
x_t 是加噪后的图片。
```

对应讲义：

```text
01_正向加噪_noise_images_vs_q_sample.md
```

---

### 第 6 段：`sample_timesteps`

敲：

```python
def sample_timesteps(self, n):
    ...
```

你要能解释：

```text
一个 batch 里，每张图随机选一个 timestep。
t.shape = [B]
```

对应讲义：

```text
02_训练循环_noise_prediction_loss.md
```

---

### 第 7 段：`sample`

敲：

```python
def sample(self, model, n):
    ...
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

对应讲义：

```text
03_反向采样_sample_vs_p_sample.md
```

---

### 第 8 段：训练循环

敲：

```python
t = diffusion.sample_timesteps(images.shape[0])
x_t, noise = diffusion.noise_images(images, t)
predicted_noise = model(x_t, t)
loss = mse(noise, predicted_noise)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

对应公式：

$$
L_{\mathrm{simple}}
=
\mathbb{E}_{x_0,t,\epsilon}
\left[
\|\epsilon-\epsilon_\theta(x_t,t)\|^2
\right]
$$

这几行是 DDPM 训练最核心的代码。

---

## 3. 训练一小段

第一次训练建议只跑少量 batch：

```powershell
python learning_projects\03_ddpm_code_reading\minimal_ddpm_handwrite\minimal_ddpm_mnist.py --epochs 1 --max-batches 100
```

如果使用指定 conda 环境：

```powershell
D:\anaconda\envs\jqxx\python.exe learning_projects\03_ddpm_code_reading\minimal_ddpm_handwrite\minimal_ddpm_mnist.py --epochs 1 --max-batches 100
```

第一次运行会下载 MNIST，需要联网。

默认：

```powershell
--num-workers 0
```

这是为了避免 Windows 下 `DataLoader` 多进程 pickle 问题。等你熟悉代码后，再按环境尝试调大。

训练输出会保存在：

```text
learning_projects/03_ddpm_code_reading/minimal_ddpm_handwrite/runs/mnist/<run_name>
```

里面会有：

```text
last.pt
samples_epoch_001.png
```

每次训练默认会创建一个新的时间戳目录，避免旧结果被覆盖。最新一次训练目录会写在：

```text
learning_projects/03_ddpm_code_reading/minimal_ddpm_handwrite/runs/mnist/latest_run.txt
```

---

## 4. 训练参数建议

第一遍理解代码：

```powershell
--noise-steps 200 --epochs 1 --max-batches 100
```

这通常只能看到模糊数字轮廓。DDPM 从纯噪声一步步反推，100 个 batch 对生成质量来说很少。

想看更明显的生成效果：

```powershell
--noise-steps 200 --epochs 5 --batch-size 128 --run-name mnist_5ep
```

更接近经典 DDPM：

```powershell
--noise-steps 1000
```

但第一遍不建议直接用 1000，因为采样会更慢。

如果你有 GPU，可以直接跑：

```powershell
D:\anaconda\envs\gp_prior_flow\python.exe learning_projects\03_ddpm_code_reading\minimal_ddpm_handwrite\minimal_ddpm_mnist.py --epochs 10 --noise-steps 200 --batch-size 128 --run-name mnist_10ep
```

如果只能用 CPU，先跑：

```powershell
D:\anaconda\envs\gp_prior_flow\python.exe learning_projects\03_ddpm_code_reading\minimal_ddpm_handwrite\minimal_ddpm_mnist.py --epochs 3 --noise-steps 100 --batch-size 64 --run-name mnist_cpu_3ep --cpu
```

---

## 5. 每次 debug 先看这些 shape

最重要的 shape：

| 变量 | shape |
|---|---:|
| `images` | `[B, 1, 28, 28]` |
| `t` | `[B]` |
| `x_t` | `[B, 1, 28, 28]` |
| `noise` | `[B, 1, 28, 28]` |
| `predicted_noise` | `[B, 1, 28, 28]` |
| `samples` | `[n, 1, 28, 28]` |

只要这些 shape 对了，DDPM 主线大概率就是通的。

---

## 6. 第一遍不要加的功能

先不要加：

```text
EMA
DDIM
classifier-free guidance
learned variance
cosine schedule
text condition
latent diffusion
mixed precision
distributed training
```

这些功能会让代码看起来更像真实项目，但会干扰你第一遍理解。

---

## 7. 手敲时的核心检查问题

每敲完一段，问自己：

```text
这一段对应论文哪个公式？
这个变量对应哪个论文符号？
这个变量 shape 是多少？
这个变量在 CPU 还是 GPU？
这个变量 dtype 是 float 还是 long？
```

如果这五个问题答不上来，先不要继续往后敲。
