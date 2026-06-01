# 04 `timestep_embedding`：为什么模型必须知道 `t`

本章目标：看懂为什么 DDPM 的模型输入不只是图片 `x_t`，还必须输入 timestep `t`，以及代码怎样把一个整数 `t` 变成神经网络能用的向量。

---

## 1. 这段代码解决什么问题？

DDPM 训练时，模型看到的是：

```text
输入：x_t 和 t
输出：预测噪声 epsilon_theta(x_t, t)
```

为什么不能只输入 `x_t`？

因为不同 timestep 的去噪难度不同：

```text
t 小：图片还比较清楚，只需要去掉少量噪声。
t 大：图片接近纯噪声，需要处理很强的噪声。
```

同一个模型要处理所有噪声强度，所以它必须知道当前是第几步。

---

## 2. 论文里的写法

DDPM 的噪声预测器写成：

$$
\epsilon_\theta(x_t,t)
$$

这里的 `t` 不是装饰，它是模型输入的一部分。

如果去掉 `t`，模型就变成：

$$
\epsilon_\theta(x_t)
$$

这等于让模型自己猜：

```text
当前图片到底是轻微加噪，还是已经接近纯噪声？
```

这会明显增加学习难度。

---

## 3. 为什么不能直接把整数 `t` 喂给 U-Net？

`t` 是一个整数，比如：

```text
17
328
999
```

但神经网络更适合处理连续向量。

所以代码会把 `t` 编码成一个向量：

```text
t = [999]
变成
t_embedding = [0.12, -0.83, 0.44, ...]
```

这个向量再送进 U-Net 的各个模块，让模型知道当前噪声等级。

---

## 4. sinusoidal timestep embedding 公式

常见做法是用正弦余弦位置编码。可以理解为：

$$
\mathrm{emb}(t)
=
[
\cos(t\omega_0),
\ldots,
\cos(t\omega_{d/2-1}),
\sin(t\omega_0),
\ldots,
\sin(t\omega_{d/2-1})
]
$$

其中频率 $\omega_i$ 通常按指数方式排列：

$$
\omega_i
=
\exp\left(
-\frac{\log(10000)i}{d/2}
\right)
$$

把它们合起来，对应 OpenAI 官方实现：

$$
\mathrm{args}_{b,i}
=
t_b \omega_i
$$

$$
\mathrm{embedding}_b
=
[
\cos(\mathrm{args}_{b,0:d/2}),
\sin(\mathrm{args}_{b,0:d/2})
]
$$

不用害怕这个公式。它真正做的事就是：

```text
把一个 timestep 数字，变成一串 sin/cos 特征。
不同的 t 会得到不同的向量。
相近的 t 得到的向量也比较有规律。
```

---

## 5. 极简实现：`pos_encoding()`

很多极简 DDPM 会写成这样：

```python
def pos_encoding(self, t, channels):
    inv_freq = 1.0 / (
        10000
        ** (torch.arange(0, channels, 2, device=self.device).float() / channels)
    )
    pos_enc_a = torch.sin(t.repeat(1, channels // 2) * inv_freq)
    pos_enc_b = torch.cos(t.repeat(1, channels // 2) * inv_freq)
    pos_enc = torch.cat([pos_enc_a, pos_enc_b], dim=-1)
    return pos_enc
```

功能：

```text
输入 t，输出 timestep embedding。
```

如果：

```text
t.shape = [B, 1]
channels = 256
```

那么：

```text
pos_enc.shape = [B, 256]
```

---

## 6. 逐行解释

### 6.1 `torch.arange(0, channels, 2)`

假设：

```text
channels = 8
```

那么：

```python
torch.arange(0, 8, 2)
```

得到：

```text
[0, 2, 4, 6]
```

这里每隔 2 取一个数，是因为 embedding 一半给 `sin`，一半给 `cos`。

---

### 6.2 `.float()`

把整数张量转成浮点数。

为什么要转？

因为后面要做除法、指数、三角函数，这些都应该在浮点数上做。

---

### 6.3 `10000 ** (...)`

这一步是在制造不同频率。

直觉：

```text
有些维度变化快，负责区分相近 timestep。
有些维度变化慢，负责表达长范围 timestep。
```

就像给 `t` 配了一组不同尺度的尺子。

---

### 6.4 `inv_freq`

`inv_freq` 可以读成 inverse frequency，反频率。

```python
inv_freq = 1.0 / (...)
```

它的 shape 是：

```text
[channels // 2]
```

如果：

```text
channels = 256
```

那么：

```text
inv_freq.shape = [128]
```

---

### 6.5 `t.repeat(1, channels // 2)`

假设：

```text
t.shape = [B, 1]
channels = 256
```

那么：

```python
t.repeat(1, 128)
```

会把每个 timestep 复制 128 份：

```text
[B, 1] -> [B, 128]
```

例子：

```text
t = [[10],
     [20]]
```

重复后：

```text
[[10, 10, 10, ..., 10],
 [20, 20, 20, ..., 20]]
```

---

### 6.6 `torch.sin(...)` 和 `torch.cos(...)`

```python
pos_enc_a = torch.sin(...)
pos_enc_b = torch.cos(...)
```

分别生成 sin 特征和 cos 特征。

为什么同时用 sin 和 cos？

因为它们能从不同相位表达同一个 timestep，组合起来更容易让网络区分位置和距离。

你现在不用深入推导，只要记住：

```text
sin/cos 是把整数 t 变成连续向量的一种经典方法。
Transformer 位置编码和扩散模型 timestep embedding 都常用这个思路。
```

---

### 6.7 `torch.cat([pos_enc_a, pos_enc_b], dim=-1)`

`torch.cat` 是拼接。

如果：

```text
pos_enc_a.shape = [B, 128]
pos_enc_b.shape = [B, 128]
```

那么：

```python
torch.cat([pos_enc_a, pos_enc_b], dim=-1)
```

得到：

```text
[B, 256]
```

`dim=-1` 表示在最后一个维度上拼接。

---

## 7. OpenAI 官方实现：`timestep_embedding`

本地文件：

```text
source/openai__improved-diffusion/improved_diffusion/nn.py
```

核心代码：

```python
def timestep_embedding(timesteps, dim, max_period=10000):
    half = dim // 2
    freqs = th.exp(
        -math.log(max_period) * th.arange(start=0, end=half, dtype=th.float32) / half
    ).to(device=timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = th.cat([th.cos(args), th.sin(args)], dim=-1)
    if dim % 2:
        embedding = th.cat([embedding, th.zeros_like(embedding[:, :1])], dim=-1)
    return embedding
```

这一版和极简实现思路一样，只是写法更严谨。

---

## 8. OpenAI 逐行解释

### 8.1 `half = dim // 2`

如果：

```text
dim = 256
```

那么：

```text
half = 128
```

一半给 cos，一半给 sin。

---

### 8.2 `math.log(max_period)`

`max_period` 默认是：

```text
10000
```

`math.log(10000)` 是自然对数。

这一步只是为了构造指数频率：

$$
\exp\left(-\log(10000)\frac{i}{half}\right)
$$

你可以先把它理解成：

```text
生成一组从大到小的频率。
```

---

### 8.3 `freqs[None]`

如果：

```text
freqs.shape = [128]
```

那么：

```python
freqs[None]
```

变成：

```text
[1, 128]
```

这和：

```python
timesteps[:, None]
```

的 shape：

```text
[B, 1]
```

相乘后会广播成：

```text
[B, 128]
```

---

### 8.4 `args = timesteps[:, None].float() * freqs[None]`

这一步对应公式：

$$
\mathrm{args}_{b,i}=t_b\omega_i
$$

shape：

```text
timesteps[:, None].shape = [B, 1]
freqs[None].shape = [1, half]
args.shape = [B, half]
```

---

### 8.5 `if dim % 2`

如果 `dim` 是奇数，比如：

```text
dim = 255
```

那么 sin/cos 拼接后只得到 254 维，需要补一维 0。

```python
embedding = th.cat([embedding, th.zeros_like(embedding[:, :1])], dim=-1)
```

这样保证输出永远是：

```text
[B, dim]
```

---

## 9. timestep embedding 怎么进入 U-Net？

本地文件：

```text
source/openai__improved-diffusion/improved_diffusion/unet.py
```

OpenAI 的 `UNetModel.forward()` 里有：

```python
hs = []
emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))

h = x.type(self.inner_dtype)
for module in self.input_blocks:
    h = module(h, emb)
    hs.append(h)

h = self.middle_block(h, emb)

for module in self.output_blocks:
    cat_in = th.cat([h, hs.pop()], dim=1)
    h = module(cat_in, emb)

h = h.type(x.dtype)
return self.out(h)
```

重点是这一句：

```python
emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))
```

它做了两步：

```text
1. timestep_embedding(...)：把整数 t 变成 sin/cos 向量。
2. self.time_embed(...)：再用小 MLP 把这个向量变成 U-Net 内部需要的时间特征。
```

后面每个模块都会收到：

```python
module(h, emb)
```

也就是说，U-Net 的很多层都能感知当前 timestep。

---

## 10. embedding 怎么加到特征图上？

很多 ResBlock 会做类似操作：

```python
emb_out = self.emb_layers(emb)
emb_out = emb_out[:, :, None, None]
h = h + emb_out
```

如果：

```text
h.shape = [B, C, H, W]
emb_out.shape = [B, C]
```

加上：

```python
[:, :, None, None]
```

变成：

```text
[B, C, 1, 1]
```

再和 `h` 相加时，PyTorch 会广播：

```text
[B, C, 1, 1] -> [B, C, H, W]
```

含义：

```text
每张图、每个通道加上一个和 timestep 相关的偏置。
```

这让同一个卷积网络在不同 timestep 下表现得不一样。

---

## 11. Shape 总结

假设：

```text
B = 32
dim = 256
```

| 变量 | shape | 含义 |
|---|---:|---|
| `timesteps` | `[32]` | 每张图的 timestep |
| `timesteps[:, None]` | `[32, 1]` | 方便广播 |
| `freqs` | `[128]` | 频率 |
| `args` | `[32, 128]` | timestep 乘频率 |
| `cos(args)` | `[32, 128]` | cos 特征 |
| `sin(args)` | `[32, 128]` | sin 特征 |
| `embedding` | `[32, 256]` | timestep embedding |
| `time_embed(embedding)` | `[32, time_embed_dim]` | U-Net 内部时间特征 |

---

## 12. diffusers 对照

diffusers 里 scheduler 负责 timestep 序列和噪声调度：

```text
DDPMScheduler.set_timesteps()
DDPMScheduler.step()
DDPMScheduler.add_noise()
```

而模型内部通常也会有 timestep embedding，例如：

```text
time_proj
time_embedding
```

你现在只需要理解职责分工：

```text
scheduler：决定当前 t 该怎么加噪或去噪。
model：接收 x_t 和 t，预测噪声或其他目标。
timestep embedding：把 t 变成模型能使用的向量。
```

---

## 13. 你需要手写的最小版本

建议你先手写这个函数：

```python
def timestep_embedding(t, dim, device):
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000) * torch.arange(0, half, device=device).float() / half
    )
    args = t[:, None].float() * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)

    return emb
```

然后用下面的输入检查 shape：

```python
t = torch.tensor([1, 10, 999])
emb = timestep_embedding(t, dim=256, device=t.device)
print(emb.shape)
```

你应该得到：

```text
torch.Size([3, 256])
```

---

## 14. 自测问题

1. DDPM 模型为什么要输入 `t`？
2. `timestep_embedding` 的输入 shape 和输出 shape 分别是什么？
3. `timesteps[:, None]` 做了什么？
4. `freqs[None]` 为什么可以和 `[B, 1]` 相乘？
5. `torch.cat(..., dim=-1)` 是在哪个维度拼接？
6. 为什么 embedding 后面还要经过 `self.time_embed`？
7. U-Net 的每个 block 为什么都要拿到 `emb`？

---

## 15. 本章最重要的一句话

`timestep_embedding` 的作用是把一个整数 timestep 变成神经网络能理解的连续向量，让同一个 U-Net 在不同噪声强度下执行不同的去噪策略。

