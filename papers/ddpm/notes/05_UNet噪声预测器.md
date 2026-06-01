# 05 U-Net：DDPM 里的噪声预测器

本章目标：看懂 DDPM 里 `model(x_t, t)` 不是一个神秘黑盒，而是一个输入带噪图片、输出预测噪声的 U-Net。

---

## 1. 这段代码解决什么问题？

DDPM 的训练目标是：

$$
L_{\mathrm{simple}}
=
\mathbb{E}_{x_0,t,\epsilon}
\left[
\|\epsilon-\epsilon_\theta(x_t,t)\|^2
\right]
$$

这里真正需要神经网络学习的是：

$$
\epsilon_\theta(x_t,t)
$$

代码里就是：

```python
predicted_noise = model(x_t, t)
```

所以 U-Net 的职责很明确：

```text
输入：带噪图片 x_t 和 timestep t
输出：预测噪声 predicted_noise
```

---

## 2. 输入输出 shape

假设训练 CIFAR-10 或 64x64 RGB 图片：

```text
x_t.shape = [B, 3, 64, 64]
t.shape = [B]
```

模型输出：

```text
predicted_noise.shape = [B, 3, 64, 64]
```

为什么输出也是 `[B, 3, 64, 64]`？

因为目标 `noise` 的 shape 就是：

```text
noise.shape = [B, 3, 64, 64]
```

模型是在预测每个像素、每个通道上的噪声。

---

## 3. U-Net 的整体结构

U-Net 可以先理解成四段：

```text
输入卷积
下采样路径 down path
中间 bottleneck
上采样路径 up path
输出卷积
```

空间分辨率变化类似：

```text
[B, 3, 64, 64]
-> [B, 64, 64, 64]
-> [B, 128, 32, 32]
-> [B, 256, 16, 16]
-> [B, 256, 8, 8]
-> [B, 256, 16, 16]
-> [B, 128, 32, 32]
-> [B, 64, 64, 64]
-> [B, 3, 64, 64]
```

直觉：

```text
下采样：看更大范围的结构。
中间层：在低分辨率上处理全局信息。
上采样：把信息恢复到原图分辨率。
skip connection：把早期高分辨率细节传回上采样路径。
```

---

## 4. 为什么 DDPM 常用 U-Net？

图像去噪需要两种能力：

```text
局部能力：知道某个像素附近的纹理、边缘、颜色。
全局能力：知道整张图的大结构。
```

U-Net 刚好适合：

```text
卷积层擅长局部模式。
下采样扩大感受野。
上采样恢复空间分辨率。
skip connection 保留细节。
```

所以 DDPM 论文和后续大部分图像扩散模型都用 U-Net 或 U-Net 变体作为噪声预测器。

---

## 5. 极简 U-Net 代码长什么样？

极简实现通常会有这些模块：

```text
DoubleConv
Down
Up
SelfAttention
UNet
```

训练时调用：

```python
predicted_noise = model(x_t, t)
```

会进入：

```python
UNet.forward(x_t, t)
```

这就是 PyTorch 的规则：

```text
model(...) 实际调用 model.forward(...)
```

---

## 6. `DoubleConv`

常见写法：

```python
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(1, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(1, out_channels),
        )

    def forward(self, x):
        return self.double_conv(x)
```

逐个解释：

```python
nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
```

含义：

```text
二维卷积。
输入通道数 in_channels。
输出通道数 out_channels。
卷积核大小 3x3。
padding=1 保持 H,W 不变。
```

如果：

```text
x.shape = [B, 3, 64, 64]
```

经过：

```python
nn.Conv2d(3, 64, kernel_size=3, padding=1)
```

得到：

```text
[B, 64, 64, 64]
```

`nn.GroupNorm` 是归一化层，帮助训练稳定。

`nn.GELU` 是激活函数，让网络具有非线性表达能力。

`nn.Sequential` 是把多个层按顺序打包：

```text
输入 x -> Conv -> Norm -> GELU -> Conv -> Norm -> 输出
```

---

## 7. `Down`：下采样模块

常见写法：

```python
class Down(nn.Module):
    def __init__(self, in_channels, out_channels, emb_dim=256):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels),
        )
        self.emb_layer = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_dim, out_channels),
        )

    def forward(self, x, t):
        x = self.maxpool_conv(x)
        emb = self.emb_layer(t)[:, :, None, None].repeat(1, 1, x.shape[-2], x.shape[-1])
        return x + emb
```

### 7.1 `nn.MaxPool2d(2)`

把空间分辨率减半。

```text
[B, C, 64, 64] -> [B, C, 32, 32]
```

### 7.2 `DoubleConv(in_channels, out_channels)`

改变通道数，并提取特征。

```text
[B, 64, 32, 32] -> [B, 128, 32, 32]
```

### 7.3 `self.emb_layer(t)`

把 timestep embedding 变成和当前特征通道数一样的向量。

如果：

```text
t.shape = [B, 256]
out_channels = 128
```

那么：

```text
self.emb_layer(t).shape = [B, 128]
```

### 7.4 `[:, :, None, None]`

把：

```text
[B, 128]
```

变成：

```text
[B, 128, 1, 1]
```

再通过 `repeat` 变成：

```text
[B, 128, 32, 32]
```

最后：

```python
return x + emb
```

含义：

```text
把 timestep 信息加到图像特征上。
```

---

## 8. `Up`：上采样模块

常见写法：

```python
class Up(nn.Module):
    def __init__(self, in_channels, out_channels, emb_dim=256):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = DoubleConv(in_channels, out_channels)
        self.emb_layer = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_dim, out_channels),
        )

    def forward(self, x, skip_x, t):
        x = self.up(x)
        x = torch.cat([skip_x, x], dim=1)
        x = self.conv(x)
        emb = self.emb_layer(t)[:, :, None, None].repeat(1, 1, x.shape[-2], x.shape[-1])
        return x + emb
```

### 8.1 `nn.Upsample(scale_factor=2)`

把空间分辨率放大 2 倍：

```text
[B, C, 16, 16] -> [B, C, 32, 32]
```

### 8.2 `torch.cat([skip_x, x], dim=1)`

把下采样路径保存的特征 `skip_x` 拼回来。

如果：

```text
skip_x.shape = [B, 128, 32, 32]
x.shape = [B, 128, 32, 32]
```

那么：

```text
torch.cat([skip_x, x], dim=1).shape = [B, 256, 32, 32]
```

`dim=1` 是通道维度。

为什么要拼接？

```text
上采样恢复分辨率时，需要早期保存的高分辨率细节。
```

---

## 9. `SelfAttention`

很多 DDPM U-Net 会在某些分辨率加入 attention。

卷积擅长局部邻域，attention 擅长让远距离位置互相看见。

直觉：

```text
卷积：看附近。
attention：看全局。
```

所以 attention 可以帮助模型处理更长距离的结构关系。

第一阶段你不需要手写完整 attention。先做到：

```text
知道它插在 U-Net 中间某些层。
知道它不改变整体输入输出 shape。
知道它增强全局建模能力。
```

---

## 10. OpenAI 官方 `UNetModel.forward()`

本地文件：

```text
source/openai__improved-diffusion/improved_diffusion/unet.py
```

核心代码：

```python
def forward(self, x, timesteps, y=None):
    hs = []
    emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))

    if self.num_classes is not None:
        emb = emb + self.label_emb(y)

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

这就是官方 U-Net 的主线。

---

## 11. OpenAI 逐行解释

### 11.1 `hs = []`

`hs` 用来保存下采样路径里的中间特征。

这些特征后面会通过 skip connection 给上采样路径使用。

---

### 11.2 `emb = self.time_embed(...)`

把 timestep 编码成时间特征。

```python
timestep_embedding(timesteps, self.model_channels)
```

先得到 sin/cos embedding。

```python
self.time_embed(...)
```

再经过 MLP，变成 U-Net block 需要的时间向量。

---

### 11.3 `h = x.type(self.inner_dtype)`

把输入转换成模型内部使用的 dtype。

有些模型会用 float16 加速，有些用 float32。

这句是为了保持 dtype 一致。

---

### 11.4 `for module in self.input_blocks`

这是下采样路径。

```python
h = module(h, emb)
hs.append(h)
```

每经过一个 block，就把结果存进 `hs`。

直觉：

```text
h 一边往更深层走，一边把沿路特征存起来。
```

---

### 11.5 `h = self.middle_block(h, emb)`

这是 U-Net 最中间的 bottleneck。

这时空间分辨率通常比较小，但通道数较大，适合处理全局语义和强噪声信息。

---

### 11.6 `for module in self.output_blocks`

这是上采样路径。

```python
cat_in = th.cat([h, hs.pop()], dim=1)
```

`hs.pop()` 会取出最近一次保存的 skip feature。

`th.cat(..., dim=1)` 在通道维度拼接。

然后：

```python
h = module(cat_in, emb)
```

继续上采样和融合。

---

### 11.7 `return self.out(h)`

最后输出预测噪声。

如果输入：

```text
x.shape = [B, 3, H, W]
```

那么经典 DDPM 噪声预测模型输出：

```text
self.out(h).shape = [B, 3, H, W]
```

---

## 12. 极简实现 vs OpenAI 官方实现

| 概念 | 极简实现 | OpenAI 官方实现 |
|---|---|---|
| timestep embedding | `pos_encoding()` | `timestep_embedding()` + `time_embed` |
| 下采样 | `Down` 模块 | `input_blocks` |
| 中间层 | bottleneck 代码 | `middle_block` |
| 上采样 | `Up` 模块 | `output_blocks` |
| skip connection | `torch.cat([skip_x, x], dim=1)` | `th.cat([h, hs.pop()], dim=1)` |
| 输出噪声 | `outc(x)` | `self.out(h)` |

极简实现更适合入门，因为结构可见。

OpenAI 实现更完整，因为它支持：

```text
更多分辨率
attention
class conditioning
learned variance
fp16
gradient checkpointing
```

第一遍看代码时，不要被这些工程选项拖住。先抓住主线：

```text
x_t + t -> U-Net -> predicted_noise
```

---

## 13. diffusers 对照

diffusers 里常见模型包括：

```text
UNet2DModel
UNet2DConditionModel
```

概念上仍然是：

```python
model_output = unet(sample, timestep).sample
```

对应：

$$
\epsilon_\theta(x_t,t)
$$

Stable Diffusion 里的 `UNet2DConditionModel` 还会接收文本条件：

```text
x_t
timestep
text embedding
```

但无条件 DDPM 阶段你先只需要看：

```text
x_t
timestep
```

---

## 14. 你需要手写的最小版本

第一遍不建议一上来手写完整 OpenAI U-Net。建议顺序：

1. 手写 `DoubleConv`
2. 手写 `Down`
3. 手写 `Up`
4. 手写 `timestep_embedding`
5. 拼一个小 U-Net，确认输入输出 shape 一样

最小自检代码：

```python
B = 4
x = torch.randn(B, 3, 64, 64)
t = torch.randint(0, 1000, (B,))

model = UNet(in_channels=3, out_channels=3)
y = model(x, t)

print(y.shape)
```

你应该得到：

```text
torch.Size([4, 3, 64, 64])
```

这一步通过，才说明你的 U-Net 可以作为 DDPM 的噪声预测器。

---

## 15. 自测问题

1. `model(x_t, t)` 实际调用了什么函数？
2. DDPM 里的 U-Net 输入和输出 shape 为什么一样？
3. `Down` 模块为什么要降低空间分辨率？
4. `Up` 模块为什么要用 skip connection？
5. `torch.cat(..., dim=1)` 是在哪个维度拼接？
6. timestep embedding 为什么要加到 U-Net block 里？
7. OpenAI 代码里的 `input_blocks`、`middle_block`、`output_blocks` 分别对应 U-Net 哪几部分？
8. 第一遍看 U-Net 代码时，哪些工程细节可以先跳过？

---

## 16. 本章最重要的一句话

DDPM 里的 U-Net 不是直接生成图片，而是在每个 timestep 根据 `x_t` 和 `t` 预测同 shape 的噪声 $\epsilon_\theta(x_t,t)$，训练和采样都围绕这个噪声预测器展开。

