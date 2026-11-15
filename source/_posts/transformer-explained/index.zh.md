---
title: Transformer 详解
date: "2026-11-15 16:37:46"
updated: "2026-11-15 16:37:46"
lang: zh-CN
translation_key: transformer-explained
permalink: posts/transformer-explained/
categories:
  - 学习笔记
  - LLM
tags:
  - LLM
  - Transformer
  - Self-Attention
description: 从缩放点积注意力、逐位置 FFN 和因果掩码出发，对照原论文结构图理解 Transformer 的训练与生成。
published: true
---

<!-- 此文件由 PARA/Resources/Notes 自动生成，请勿直接编辑。 -->
<!-- 来源：LLM/02-Transformer/Transformer详解.md -->

## 1. 为什么需要 Self-Attention

假设输入是一组向量，每个向量对应一个 token。若把同一个全连接网络（FFN）分别应用到每个位置，位置 $i$ 的计算就是 $y_i=\operatorname{FFN}(x_i)$。这里的“全连接”指 $x_i$ 的各个特征可以共同影响 $y_i$ 的每个特征。网络的输入只有这一行，所以改动 $x_1$、保持 $x_2$ 固定时，$y_2$ 保持不变。

例如，课程使用 `I saw a saw` 说明上下文的重要性。两个 `saw` 的初始词表示可以相同，但一个是动词，另一个是名词。若只看 token 本身，就难以区分它们。

Self-Attention 让每个位置根据当前输入，和其他位置的表示组合成新向量。
它执行的是“序列到同长度序列”的变换：输入多少个向量，就产生多少个输出向量。

![全局 Self-Attention 的位置连接](https://ccathead.github.io/img/transformer-explained/self-attention.png)

图源为 [李宏毅《Self-Attention》课件](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/self_v7.pdf)。

与 RNN 沿时间步传递隐藏状态相比，Self-Attention 可以在一层内直接建立远距离位置之间的联系，并对同一层的多个位置**并行计算**。

### 为什么同一层的多个位置可以并行计算

传统 RNN 在时间步 $t$ 计算 $h_t=f(x_t,h_{t-1})$。即使所有 $x_t$ 都已知，算 $h_3$ 仍得等 $h_2$，而 $h_2$ 又得等 $h_1$。

Self-Attention 的一层接收上一层已经算好的整段表示 $X$。可以先批量生成每个位置的 $Q,K,V$，再用 $QK^\top$ 批量算出各位置对之间的分数。比如第 3 个位置可以读取第 2 个位置的 $k_2,v_2$，而这两个向量早已由本层输入 $x_2$ 得到，所以无须等本层第 2 个位置的输出 $o_2$。所有 Query 对应的输出行都可以一起计算。全局 Attention 还让任意两个可见的位置在一层内直接交互。层与层之间仍按顺序计算，标准全局注意力的分数矩阵也会随序列长度平方增长。

已知整段输入时，可以在一层内并行计算多个位置。自回归生成时，新选出的 token 会成为下一步的输入，因此生成步骤有先后顺序。

## 2. Attention 如何计算

### 2.1 Query、Key 和 Value

为便于对应程序实现，本篇统一使用**行向量**：序列中每个位置占矩阵的一行。李宏毅老师课程部分图示使用列向量，因此矩阵乘法方向看起来不同，但计算含义一致。

先忽略 batch。设序列长度为 $T$，隐藏维度为 $d$，输入可以表示为：

{% raw %}
<div class="math-display">
\[
X\in\mathbb{R}^{T\times d}
\]
</div>
{% endraw %}
对输入做三个不同的线性投影：

{% raw %}
<div class="math-display">
\[
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
\]
</div>
{% endraw %}
其中 $W_Q,W_K\in\mathbb{R}^{d\times d_k}$，$W_V\in\mathbb{R}^{d\times d_v}$，都是通过训练学习的参数。$d_k$ 是每个注意力头里 Query 和 Key 各自的特征数，两者同宽才能做点积。$d_v$ 是该头里 Value 的特征数，也是加权求和后单个头的输出宽度。

可以用下面的类比理解三者的作用：

- Query：当前位置要寻找什么信息；
- Key：每个候选位置用于匹配的信息；
- Value：匹配之后实际被读取和组合的信息。
把每个位置想成字典中的一条记录。Key 像供查找的索引，Value 像取回的内容，Query 像查询请求。Attention 为所有可见记录计算匹配权重，再把它们的 Value 加权合成一个向量。
这些是帮助理解的类比，不代表向量各维度具有预先指定的语义。
三个向量都由输入表示和可训练矩阵计算得到。
同一个位置既可以发出 Query，也可以作为其他位置读取的 Key 和 Value。

### 2.2 匹配、归一化与加权求和

位置 $i$ 对位置 $j$ 的匹配分数(Attention Score)为：

{% raw %}
<div class="math-display">
\[
s_{ij}=\frac{q_i k_j^\top}{\sqrt{d_k}}
\]
</div>
{% endraw %}
点积经过缩放后，在候选位置维度上进行 Softmax：

{% raw %}
<div class="math-display">
\[
a_{ij}=\frac{\exp(s_{ij})}{\sum_{r=1}^{T}\exp(s_{ir})}
\]
</div>
{% endraw %}
对于固定的 $i$，权重满足 $\sum_j a_{ij}=1$。

最后聚合 Value：

{% raw %}
<div class="math-display">
\[
o_i=\sum_{j=1}^{T}a_{ij}v_j
\]
</div>
{% endraw %}
这三个步骤分别回答：

- 计算所有位置对当前需求的匹配分数（注意力分数）
- 各位置分配多少权重？
- 实际从这些位置读出什么？

### 2.3 一个计算例子

设一个 Query、两个 Key 和两个 Value 为：

{% raw %}
<div class="math-display">
\[
q=[1,0],\quad k_1=[1,0],\quad k_2=[0,1]
\]
</div>
{% endraw %}
{% raw %}
<div class="math-display">
\[
v_1=[2,0],\qquad v_2=[0,4]
\]
</div>
{% endraw %}
因为 $d_k=2$，缩放分数为：

{% raw %}
<div class="math-display">
\[
s=[1/\sqrt{2},0]\approx[0.7071,0]
\]
</div>
{% endraw %}
经过 Softmax：

{% raw %}
<div class="math-display">
\[
a\approx[0.6698,0.3302]
\]
</div>
{% endraw %}
输出为：

{% raw %}
<div class="math-display">
\[
o=0.6698[2,0]+0.3302[0,4]\approx[1.3396,1.3208]
\]
</div>
{% endraw %}
权重更大只表示加权系数更大；实际贡献还取决于 Value 的大小和方向（乘以Value），不能仅凭权重认定哪个位置在语义上更重要。

### 2.4 矩阵形式与张量形状

将所有位置一次性计算，可写成：

{% raw %}
<div class="math-display">
\[
O=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V
\]
</div>
{% endraw %}
其中 $M$ 是掩码；没有限制时可以取零矩阵。Softmax 对每个 Query 对应的一行进行归一化。

| 对象 | 形状 | 含义 |
|---|---|---|
| $X$ | $T\times d$ | 输入表示 |
| $Q,K$ | $T\times d_k$ | Query 和 Key |
| $V$ | $T\times d_v$ | 待读取的信息 |
| $QK^\top$ | $T\times T$ | 每个位置对每个位置的分数 |
| $A$ | $T\times T$ | Softmax 后的权重 |
| $O=AV$ | $T\times d_v$ | 聚合后的表示 |

Attention Matrix $A$ 的第 $i$ 行描述位置 $i$ 如何读取整段序列。它是根据当前输入计算出来的中间结果；$W_Q,W_K,W_V$ 才是模型参数。

缩放因子 $\sqrt{d_k}$ 用于控制点积的尺度。在分量独立、均值为零且方差为一的简化假设下，点积的方差随 $d_k$ 增长。过大的分数可能使 Softmax 过于尖锐；缩放可以缓解这一问题。
## 3. Multi-Head Attention

一组 Attention 产生一组匹配与聚合结果。多头 Attention 使用多组投影，在不同表示子空间中分别计算 Attention，再组合它们的结果。

![以两个头为例的 Multi-Head Self-Attention](https://ccathead.github.io/img/transformer-explained/multi-head-attention.png)

图源为 [李宏毅《Self-Attention》课件第 26 页](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/self_v7.pdf)。

设有 $h$ 个头，第 $r$ 个头为：

{% raw %}
<div class="math-display">
\[
O_r=\operatorname{Attention}(XW_Q^{(r)},XW_K^{(r)},XW_V^{(r)})
\]
</div>
{% endraw %}
多头输出为：

{% raw %}
<div class="math-display">
\[
\operatorname{MHA}(X)=\operatorname{Concat}(O_1,\ldots,O_h)W_O
\]
</div>
{% endraw %}
常见配置为 $d_k=d_v=d/h$。各头输出沿特征维拼接成 $hd_v$ 维，再乘以 $W_O\in\mathbb{R}^{hd_v\times d}$，混合各头信息并投影回 $d$ 维。

若 $d=512$、$h=8$，每头维度为 64，加入 batch 后的常见形状为：

```text
输入                [B, T, 512]
Q / K / V           [B, 8, T, 64]
Attention Scores    [B, 8, T, T]
各头输出            [B, 8, T, 64]
拼接并输出投影      [B, T, 512]
```

这里的转置只交换 $K$ 的最后两个维度。

```
Q：          [B, 8, T, 64]
K 转置后：   [B, 8, 64, T]
矩阵乘法：   [B, 8, T,  T]
```
## 4. 位置信息与 Mask

### 4.1 为什么要加入位置表示

不带位置或顺序约束的全局 Self-Attention 根据向量内容进行匹配。如果把输入行顺序一起打乱，输出会随之以相同方式重排，它不能仅凭 token 内容判断哪个位置先出现。

因此，模型需要引入位置线索。
原始 Transformer 将位置编码加到 Token Embedding 上。

{% raw %}
<div class="math-display">
\[
x_i=\sqrt{d}\,e_i+p_i
\]
</div>
{% endraw %}
$e_i$ 表示未经缩放的 token embedding，$p_i$ 是同维度的位置编码。原论文先用 $\sqrt{d}$ 缩放 embedding，再与位置编码相加。原始论文使用不同频率的正弦和余弦：

{% raw %}
<div class="math-display">
\[
PE(pos,2r)=\sin\left(\frac{pos}{10000^{2r/d}}\right)
\]
</div>
{% endraw %}
{% raw %}
<div class="math-display">
\[
PE(pos,2r+1)=\cos\left(\frac{pos}{10000^{2r/d}}\right)
\]
</div>
{% endraw %}
其中 $pos$ 是位置，$r$ 是成对的维度索引。固定位置编码没有需要训练的查表参数，也可以采用可学习的位置向量。

现代模型可能采用 RoPE 等不同机制，并非都把位置向量加到 Embedding 上。

### 4.2 Causal Mask：禁止读取未来

Encoder 可以读取完整输入，但自回归 Decoder 必须遵循生成顺序。位置 $i$ 只能读取截至当前位置的输入，不能读取位置 $j>i$ 的 token。

用加性掩码表示：

{% raw %}
<div class="math-display">
\[
M_{ij}=\begin{cases}
0,&amp;j\leq i\\
-\infty,&amp;j&gt;i
\end{cases}
\]
</div>
{% endraw %}
掩码在 Softmax 之前加到分数上，被禁止的位置获得零权重。四个位置的可见关系为：

```text
          Key 1  Key 2  Key 3  Key 4
Query 1     ✓      ×      ×      ×
Query 2     ✓      ✓      ×      ×
Query 3     ✓      ✓      ✓      ×
Query 4     ✓      ✓      ✓      ✓
```

这里允许读“当前位置”，因为当前位置的输入用于预测下一个 token。

### 4.3 Padding Mask：忽略填充位置

Batch 中的序列长度不同，通常需要用 PAD 补齐。Padding Mask 阻止正常位置把注意力分配给填充的 Key。

Causal Mask 控制可见的时间方向，Padding Mask 排除人工填充位置，两者可以同时使用。

## 5. Transformer Block

Attention 完成位置之间的信息交互，还需要非线性变换和适合深层堆叠的结构。Transformer Block 因此组合了 FFN、残差连接与归一化。

### 5.1 Position-wise Feed-Forward Network

FFN 对各个位置分别应用同一组参数：

{% raw %}
<div class="math-display">
\[
\operatorname{FFN}(x)=\sigma(xW_1+b_1)W_2+b_2
\]
</div>
{% endraw %}
其中 $W_1\in\mathbb{R}^{d\times d_{ff}}$，$W_2\in\mathbb{R}^{d_{ff}\times d}$。原始 Transformer 使用 ReLU 作为激活函数。

```text
[B, T, d]
   → 第一层线性变换 [B, T, d_ff]
   → 非线性激活
   → 第二层线性变换 [B, T, d]
```

回到 `I saw a saw`。同一层的两个 `saw` 先通过 Attention 得到各自的上下文向量，例如一个读到主语 `I`，另一个读到冠词 `a`。随后，**同一层**的 FFN 用同一组权重分别处理这两个向量。输入向量不同，输出也可以不同。第一层线性变换把每行扩到 $d_{ff}$ 个特征，ReLU 提供非线性，第二层变换把这一行投回 $d$ 维。到了下一层，该层的 FFN 有自己的一组权重，对该层所有位置共享。

### 5.2 残差连接

残差连接将子层输入与变换结果相加：

{% raw %}
<div class="math-display">
\[
y=x+F(x)
\]
</div>
{% endraw %}
它提供直接的信息和梯度路径，便于深层网络优化。残差相加要求输入与输出维度一致，这也是 Attention 输出投影和 FFN 最后都回到 $d$ 维的原因。

### 5.3 Layer Normalization

对于一个位置的向量 $x\in\mathbb{R}^d$，LayerNorm 在该向量的特征维度上计算均值和方差：

{% raw %}
<div class="math-display">
\[
\mu=\frac{1}{d}\sum_{r=1}^{d}x_r,\qquad
\sigma^2=\frac{1}{d}\sum_{r=1}^{d}(x_r-\mu)^2
\]
</div>
{% endraw %}
{% raw %}
<div class="math-display">
\[
\operatorname{LN}(x)=\gamma\odot\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta
\]
</div>
{% endraw %}
$\gamma,\beta\in\mathbb{R}^d$ 是可训练的缩放与平移参数，$\epsilon$ 用于数值稳定。对 $[B,T,d]$ 输入，通常每个样本的每个位置都独立沿最后一维归一化。

例如，某个位置的向量是 $[1,3]$，LayerNorm 就用这两个特征算出均值 $2$ 和方差 $1$。同批次中的其他句子和同句的其他位置都各算各的。以序列上的 BatchNorm 为例，训练时通常沿 batch 和位置维汇总每个特征通道的统计量。

### 5.4 Post-Norm 与 Pre-Norm

原始 Transformer 使用 Post-Norm。忽略 Dropout，Encoder Block 为：

{% raw %}
<div class="math-display">
\[
U=\operatorname{LN}(X+\operatorname{MHA}(X))
\]
</div>
{% endraw %}
{% raw %}
<div class="math-display">
\[
Y=\operatorname{LN}(U+\operatorname{FFN}(U))
\]
</div>
{% endraw %}
$X$ 是该层输入，$U$ 是 Post-Norm 中 Attention 子层的输出，$Y$ 是整层输出。三者均为 $T\times d$。在 Pre-Norm 中，LayerNorm 放在 Attention 或 FFN 的入口，$U$ 和 $Y$ 分别表示两次残差相加后的结果。

{% raw %}
<div class="math-display">
\[
U=X+\operatorname{MHA}(\operatorname{LN}(X))
\]
</div>
{% endraw %}
{% raw %}
<div class="math-display">
\[
Y=U+\operatorname{FFN}(\operatorname{LN}(U))
\]
</div>
{% endraw %}
两者改变的是归一化相对于残差支路的位置。学习原始架构时应固定一种排列，读现代模型时再核对具体结构，避免把不同版本的 Block 画在同一张图中。

## 6. 原始 Transformer 的 Encoder–Decoder

输入序列经过 Encoder，Decoder 在输入表示和已生成输出的条件下产生目标序列。
输入与输出长度不必相同，例如翻译任务。

### 6.1 Encoder：构造输入的上下文化表示

Encoder 的数据流为：

```text
源文本 → Token IDs → Embedding + Position
                         ↓
              Encoder Block × N
              ├── Self-Attention + Add & Norm
              └── FFN + Add & Norm
                         ↓
              Encoder Hidden States
```

每个 Encoder Block 都更新整段输入的表示。经过多层后，输出仍然与输入位置一一对应，但各向量已经融合上下文。它不是把整段输入压缩为一个固定向量，而是保留一组可供 Decoder 读取的向量。

### 6.2 Decoder：利用历史输出与输入表示

原始 Decoder 每个 Block 有三个子层：

```text
目标序列的前缀表示
       ↓
Masked Self-Attention + Add & Norm
       ↓
Cross-Attention + Add & Norm ← Encoder 输出
       ↓
FFN + Add & Norm
```

以 `I love cats` → `我 爱 猫` 为例。预测“猫”时，Masked Self-Attention 先汇集目标侧 `<BOS> 我 爱` 的信息。Cross-Attention 再用该目标位置的表示生成 Query，与 Encoder 提供的源句各位置的 Key 匹配。假如 `cats` 位置得分较高，它的 Value 获得更大的加权系数。汇总的源句信息随后参与当前目标位置的词表预测。

设 Decoder 当前层第一次 Add & Norm 后的表示为 $D\in\mathbb{R}^{T_{tgt}\times d}$，Encoder 输出为 $H\in\mathbb{R}^{T_{src}\times d}$。Cross-Attention 的投影为：

{% raw %}
<div class="math-display">
\[
Q=DW_Q,\qquad K=HW_K,\qquad V=HW_V
\]
</div>
{% endraw %}
Query 来自 Decoder，Key 和 Value 来自 Encoder，匹配矩阵形状为 $T_{tgt}\times T_{src}$。它可以让不同目标位置读取不同的源位置。
源输入在生成前已经完整可用，因此通常只需屏蔽源 padding，不需要对源位置施加目标序列的因果遮挡。

三种 Attention 的区别可整理为：

| 位置 | Query 来源 | Key / Value 来源 | 可见范围 |
|---|---|---|---|
| Encoder Self-Attention | 源序列 | 同一源序列 | 完整有效输入 |
| Decoder Self-Attention | 目标前缀 | 同一目标前缀 | 当前及之前的位置 |
| Decoder Cross-Attention | Decoder 表示 | Encoder 输出 | 完整有效源序列 |

Self-Attention 中的“Self”指 Q、K、V 来自同一序列，并不意味着一个 token 只关注自己。

### 6.3 输出层

设 $D_{\mathrm{final}}$ 为 Decoder 最后一层的输出，将它映射到目标词表。

{% raw %}
<div class="math-display">
\[
Z=D_{\mathrm{final}}W_{\mathrm{vocab}}+b_{\mathrm{vocab}}
\]
</div>
{% endraw %}
其中 $W_{\mathrm{vocab}}\in\mathbb{R}^{d\times \lvert \mathcal V\rvert}$。Logits 的形状从 $[B,T_{tgt},d]$ 变为 $[B,T_{tgt},\lvert \mathcal V\rvert]$，Softmax 沿词表维度计算，得到下一 token 的概率。

不要混淆两个 Softmax：Attention 中的 Softmax 对“上下文位置”分配权重，输出层的 Softmax 对“词表候选 token”分配概率。

## 7. 训练并行，生成逐步

### 7.1 Teacher Forcing 与标签错位

训练时已经知道完整目标序列，可以把真实前缀送入 Decoder，这称为 Teacher Forcing。以下 token 切分仅用于示意：

```text
Decoder 输入： <BOS>  我   喜欢  学习
预测目标：       我   喜欢  学习  <EOS>
```

输入位置 1 的 `<BOS>` 预测“我”，输入位置 2 的“我”预测“喜欢”，依次类推。Causal Mask 阻止各位置读到右侧答案，目标错位则确定每个位置到底在预测什么。

因此可以在一次前向计算中并行得到所有位置的预测，并累计交叉熵损失。并行计算并没有让模型看到未来 token。

### 7.2 自回归生成

生成时没有真实目标，模型只能使用自己已经输出的 token：

```text
<BOS>            → 我
<BOS> 我         → 喜欢
<BOS> 我 喜欢    → 学习
…                → <EOS>
```

生成通常在选择出 EOS 或达到长度限制时停止。概率如何转成具体 token，取决于 Greedy、Beam Search 或 Sampling 等解码策略；这些策略不属于 Attention 的内部计算。

目标前缀是预测当前 token 时已知的目标侧输入，包括起始标记和之前的目标 token。Teacher Forcing 使用参考译文中的真实前缀。生成时，模型前缀由起始标记和模型已经选出的 token 组成。假如参考译文开头是“我 喜欢”，模型先选了“我 爱”，后续预测就以 `<BOS> 我 爱` 为条件。

## 8. 与 LLM 的联系：Decoder-only

原始 Transformer 是 Encoder–Decoder，而常见生成式 LLM 使用 Decoder-only 架构。这里的“Decoder-only”通常表示一组带因果 Self-Attention 的 Block。

```text
Prompt / 前缀 Token IDs
        ↓
Token Embedding 与位置机制
        ↓
Causal Transformer Block × N
├── Causal Self-Attention
├── FFN
└── 残差连接与归一化
        ↓
输出归一化（视架构而定）
        ↓
LM Head → 词表 Logits → 下一 Token
```

输入和生成结果位于同一条序列中。Prompt 虽然不是通过独立 Encoder 编码，仍然可以作为后续位置的上下文，被因果 Attention 读取。

例如取 $B=2,T=4,d=8,h=2,d_{ff}=32,\lvert \mathcal V\rvert=100$，标准等维多头配置的一次形状流动为：

| 步骤 | 形状 |
|---|---|
| Token IDs | $[2,4]$ |
| Embedding / Block 输入 | $[2,4,8]$ |
| 每组 Q、K、V | $[2,2,4,4]$ |
| Attention Scores | $[2,2,4,4]$ |
| 聚合 Value | $[2,2,4,4]$ |
| 拼接与输出投影 | $[2,4,8]$ |
| FFN 中间表示 | $[2,4,32]$ |
| Block 输出 | $[2,4,8]$ |
| LM Head Logits | $[2,4,100]$ |

生成下一 token 时，通常使用前缀最后一个有效位置的词表分布。KV Cache 等优化改变重复计算的方式。

## 9. 对照原论文 Figure 1 梳理 Encoder–Decoder

![原始 Transformer Encoder–Decoder 结构图](https://ccathead.github.io/img/transformer-explained/transformer-figure-1.png)

图源为 [Vaswani 等，Attention Is All You Need，Figure 1](https://arxiv.org/html/1706.03762#S3.F1)。

### 9.1 左侧 Encoder

1. **Inputs → Input Embedding → Positional Encoding**。源句 token 转为 $d$ 维向量，按原论文做 Embedding 缩放后，加上同宽的位置编码。圆圈中的加号表示逐元素相加。
2. **Multi-Head Attention → Add & Norm**。来自同一层输入的三条线提供 Q、K、V 的投影输入。每个源位置可汇集整段有效源序列的信息。旁路把子层输入加回子层输出，然后做 LayerNorm。
3. **Feed Forward → Add & Norm**。同一个 FFN 分别变换每个位置，随后再次做残差相加和 LayerNorm。左侧的 $N\times$ 表示整个两子层结构重复 $N$ 层。原论文 Base 模型为 6 层，各层结构相同，各自学习参数。

### 9.2 右侧 Decoder

1. **Outputs (shifted right) → Output Embedding → Positional Encoding**。训练时将目标序列右移一位，在开头放入起始标记，嵌入后加入位置编码。生成时使用当前已有的目标前缀。
2. **Masked Multi-Head Attention → Add & Norm**。Q、K、V 都来自目标侧，因果掩码限制每行读取当前及更早的输入位置。
3. **Multi-Head Attention → Add & Norm**。这是 Cross-Attention。图中横跨左右两侧、来自 Encoder 顶部的两条输入分支用于生成 K 和 V。右侧下方送来的目标表示用于生成 Q。每一层 Decoder 都读取最终 Encoder 输出。残差旁路连接的是这一子层的 Decoder 输入。
4. **Feed Forward → Add & Norm**。逐位置更新已经汇集目标历史和源句信息的表示。右侧的 $N\times$ 包住上述三个子层，原论文 Base 模型同样堆叠 6 层。两侧每个 Add & Norm 都采用 Post-Norm。原论文在子层输出做 Dropout 后再走残差相加和归一化，前面的公式省略了 Dropout。
5. **Linear → Softmax → Output Probabilities**。位于 Decoder 堆叠之外的 Linear 把每个位置投影成词表 logits，Softmax 沿词表轴得到概率。训练会在一次前向中计算所有目标位置的预测。推理取当前前缀最后一个位置的概率，选出新 token 后，把它接回右侧底部作为下一步的输入。

## 10. 小结

Transformer 的知识可以围绕三个层次理解：

1. **信息交互**：Q 与 K 计算位置权重，权重聚合 V；多头提供多组交互方式，位置机制与 Mask 引入顺序和可见范围。
2. **表示更新**：Attention、FFN、残差与归一化组成 Block，多层 Block 逐步构造上下文化表示。
3. **任务组织**：Encoder–Decoder 实现条件序列生成；Decoder-only 在同一序列上实现自回归语言建模。

阅读完成后，可以检查自己是否能够从一条输入序列出发，说明 Q/K/V 来源、每次 Softmax 的维度、Mask 的作用，以及 Encoder–Decoder 与 Decoder-only 的信息流区别。

## 参考资料

主要知识来源：

- [李宏毅：ML 2021 Spring 官方课程主页](https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php)
- [Self-Attention 官方课件](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/self_v7.pdf)
- [Transformer / Seq2Seq 官方课件](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/seq2seq_v9.pdf)
- [Normalization 官方课件](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/normalization_v4.pdf)

公式核对与补充：

- [Vaswani et al., Attention Is All You Need, 2017](https://arxiv.org/abs/1706.03762)：缩放点积、多头、FFN、原始 Post-Norm 与位置编码。
- [Ba et al., Layer Normalization, 2016](https://arxiv.org/abs/1607.06450)：LayerNorm 的定义。
- [Xiong et al., On Layer Normalization in the Transformer Architecture, 2020](https://arxiv.org/abs/2002.04745)：Pre-Norm 与 Post-Norm 的进一步讨论。
