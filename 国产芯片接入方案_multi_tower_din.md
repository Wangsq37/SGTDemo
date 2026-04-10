# TorchEasyRec 国产芯片接入方案

## 范围

本文以我已经在本地核对过的 example 为例：

- 仓库：`/home/azureuser/wsq/SGTDemo/torcheasyrec_demo/TorchEasyRec`
- 运行脚本：`TorchEasyRec/demo.sh`
- 配置：`TorchEasyRec/multi_tower_din_taobao_local.config`
- 入口：`torchrun -m tzrec.train_eval / eval / export / predict`

目标不是泛泛讨论“怎么适配国产芯片”，而是针对这个 example，给出两条实际可落地的迁移路线：

1. 直接写 Triton 代码替换热点算子
2. 通过中间层方案接入国产芯片，核心参考 FlagTree

## 当前 example 的真实依赖结构

这个 example 的主干不是走 `tzrec/ops/*` 自定义 kernel，而是：

- 配置加载：`tzrec/main.py`
- 数据读取：`tzrec/datasets/parquet_dataset.py`
- FG 解析：`tzrec/datasets/data_parser.py` + `pyfg`
- 模型主体：`tzrec/models/multi_tower_din.py`
- embedding 路径：`tzrec/modules/embedding.py`
- DIN attention：`tzrec/modules/sequence.py`
- MLP：`tzrec/modules/mlp.py`
- 稀疏底座：`torchrec` + `fbgemm`

这个判断很重要，因为它直接决定迁移难点：

- `DINEncoder`、`MLP` 这种 dense 算子，适配难度相对低
- `EmbeddingGroup -> TorchRec -> FBGEMM` 这条 sparse/embedding 链路，才是国产芯片适配的真正难点

也就是说，单纯把几个 dense 算子改成 Triton，并不能自动解决整个 example 的迁移问题。

## 方案一：直接写 Triton 代码替换算子

### 适用前提

这条路线适合下面的情况：

- 目标芯片已经有 Triton 兼容能力
- 或者目标芯片能通过 Triton 兼容编译器正常编译运行 Triton kernel
- 你愿意在 TorchEasyRec 内部维护一套 operator 分发逻辑

对当前 example，这条路线的核心思路是：

- 不动整体训练/评估/导出流程
- 只替换热点 dense 算子
- 在 TorchEasyRec 内保留 `PYTORCH` fallback

### TorchEasyRec 里已经存在的 Triton 代码基础

仓库已经有一套可参考的模式：

- `tzrec/ops/layer_norm.py`
- `tzrec/ops/position.py`
- `tzrec/ops/_pytorch/*`
- `tzrec/ops/_triton/*`

它们的共同模式是：

1. 外层 API 文件负责统一入口
2. `kernel == Kernel.TRITON` 时走 Triton 实现
3. 否则走 PyTorch 实现

例如：

- `tzrec/ops/layer_norm.py`
- `tzrec/ops/position.py`

这套模式本身就很适合国产芯片迁移，因为它天然支持：

- 先保留 PyTorch 基线
- 再逐个切换到 Triton 实现

### 以当前 example 为例，优先替换哪些算子

对于 `multi_tower_din`，我建议优先从下面几类算子下手：

1. DIN attention 核心计算
2. MLP 中的线性层 + activation + dropout 融合
3. 常见 pointwise / reduce / normalization

对应代码落点：

- DIN attention：`tzrec/modules/sequence.py`
- MLP：`tzrec/modules/mlp.py`
- activation：`tzrec/modules/activation.py`
- 如果引入统一分发层，建议新增 `tzrec/ops/din_attention.py`、`tzrec/ops/mlp_fused.py`

### 对当前 example 的建议改法

建议不要一上来直接改 `MultiTowerDIN` 的业务结构，而是先把“算子边界”抽出来。

建议的改造顺序：

1. 在 `tzrec/modules/sequence.py` 中，把 `DINEncoder.forward()` 里的注意力计算抽成独立函数
2. 新增统一入口文件，例如 `tzrec/ops/din_attention.py`
3. 在这个文件里提供：
   - `pytorch_din_attention(...)`
   - `triton_din_attention(...)`
   - `din_attention(..., kernel=...)`
4. 再让 `DINEncoder` 调用统一入口，而不是直接手写 `cat -> mlp -> linear -> mask -> softmax -> matmul`

这样做的好处是：

- 改动面小
- 不破坏现有 example 结构
- 以后同一个算子可以被别的模型复用

### 这条路线的最大收益

最大收益是 dense 算子能较快迁移，而且能和 TorchEasyRec 现有 `Kernel` 机制对齐。

这条路线最适合替换：

- attention 类
- layer norm / rms norm / swish layer norm
- position embedding 类
- 一些融合 pointwise 算子

### 这条路线的最大风险

风险不在 Triton 代码本身，而在 sparse/embedding。

当前 example 的 embedding 路径强依赖：

- `torchrec`
- `EmbeddingBagCollection`
- `EmbeddingCollection`
- `fbgemm`

也就是说，如果国产芯片环境没有对应的 TorchRec/FBGEMM 支撑，那么：

- 你就算把 DIN attention、MLP 都改成 Triton
- 训练主流程仍然可能卡死在 embedding lookup / jagged tensor / sparse kernel 上

所以对这个 example，直接写 Triton 的实际范围通常是：

- 先迁移 dense 热点
- sparse/embedding 另外处理

## 方案二：通过中间层接入国产芯片

## 先澄清 FlagTree 的定位

严格说，FlagTree 更像：

- Triton 的多后端兼容编译器
- 多芯片统一编译层
- 一个“中间层/编译后端”

而不是一个简单的“替换 PyTorch 算子的 Python 包”。

公开仓库说明里，它强调的是：

- 它是从 Triton fork 出来的统一编译器
- 目标是单仓多后端支持
- 通过 `FLAGTREE_BACKEND=backendxxx` 为不同 backend 构建

这意味着它更适合承担下面这个角色：

- TorchEasyRec 不直接面对每家芯片 SDK
- TorchEasyRec 只面对统一的 Triton 风格算子层
- 由 FlagTree 把 Triton/中间表示继续下沉到不同国产芯片 backend

### 对当前 example，这条路线应该怎么理解

如果你选“中间层”方案，建议不要理解成“把整个 TorchEasyRec 直接交给 FlagTree 就结束了”。

更现实的理解是：

1. 把 TorchEasyRec 的热点算子调用抽象成稳定接口
2. 让这些接口尽量只暴露张量语义，不暴露具体芯片 SDK
3. 中间层负责：
   - Triton 风格 kernel 编译
   - backend 选择
   - runtime dispatch
4. TorchEasyRec 只知道自己在调用某个统一 operator

### 当前 example 下，中间层最适合接在哪一层

对 `multi_tower_din` 这个 example，我建议中间层接在下面三层之间：

1. `tzrec/modules/*`
2. `tzrec/ops/*`
3. 具体 backend 实现

也就是：

- `MultiTowerDIN`、`DINEncoder`、`MLP` 这些业务模块不直接感知国产芯片
- 它们只调用 `tzrec/ops/*` 里的统一 operator
- 再由 `tzrec/ops/*` 调用：
  - PyTorch fallback
  - Triton 实现
  - FlagTree backend 实现
  - 或厂商自定义 PyTorch extension

这才是比较稳的“中间层方案”。

### 为什么说这条路线更适合大规模迁移

因为它把问题拆成了两部分：

1. TorchEasyRec 代码结构的稳定性
2. 芯片后端实现的可替换性

这样以后你换芯片时，理论上只需要换 backend 实现，而不是每次重写模型代码。

### 但这条路线要注意一个现实问题

如果你追求的是“用户层完全不改 PyTorch API”，那么单靠 FlagTree 还不够。

这里需要补充一个相关事实：

- FlagGems 的定位更接近“ATen/backend 注册层”
- 它公开说明里强调的是“通过注册到 PyTorch 的 ATen backend，实现不改底层 API 的切换”

所以更准确的工程组合通常是：

- FlagTree：承担 Triton 多后端编译能力
- FlagGems/ATen 注册层：承担更无侵入的 PyTorch operator 替换

换句话说：

- 如果你要的是“中间层编译能力”，FlagTree 合适
- 如果你要的是“尽量不改上层 API 的 operator 覆盖”，ATen 注册层更关键

这个判断是结合两边公开描述做出的工程推断。

## 基于当前 example 的中间层改造建议

### 推荐的分层方式

我建议把当前 example 的迁移分成三层：

### 第一层：业务层不动

尽量不改这些文件的业务结构：

- `tzrec/models/multi_tower_din.py`
- `tzrec/main.py`
- `demo.sh`

### 第二层：算子适配层

新增或扩展统一 operator 接口：

- `tzrec/ops/din_attention.py`
- `tzrec/ops/mlp_fused.py`
- `tzrec/ops/embedding_lookup.py`
- `tzrec/ops/softmax_masked.py`

接口层只负责：

- 参数规范化
- kernel/backend 选择
- fallback

### 第三层：backend 层

backend 层再分为：

- PyTorch 基线实现
- Triton 实现
- FlagTree backend 实现
- 厂商自定义扩展实现

这样做之后，当前 example 的迁移路径就变成：

`MultiTowerDIN`
-> `DINEncoder / MLP / EmbeddingGroup`
-> `tzrec/ops/*`
-> `PyTorch / Triton / FlagTree / vendor backend`

## 这两条路线在当前 example 上的实际对比

### 路线 A：直接写 Triton

优点：

- 性能上限高
- 改造目标明确
- 可以复用 TorchEasyRec 现有 `ops/_triton` 结构
- 对 dense 算子最直接

缺点：

- 仍然要自己解决 sparse/embedding
- 每个热点算子都要自己维护 kernel
- export / script / predict 兼容性要自己验证

### 路线 B：中间层 + FlagTree

优点：

- 更适合多芯片长期维护
- 后端切换成本低
- 上层 TorchEasyRec 业务代码更稳定
- 以后不止一个 example 可以复用这套架构

缺点：

- 初始工程改造更大
- 需要先定义统一 operator 边界
- 仅有 FlagTree 还不等于“完全无侵入”，ATen 层覆盖仍需设计

## 对当前 example 的实际推荐

如果目标是尽快让这个 example 在国产芯片上先跑起来，我建议走“分阶段混合方案”，而不是二选一。

### 第一阶段：先做中间层抽象

先把下面几个点抽成统一 operator：

- DIN attention
- MLP 里的热点 dense 算子
- 常见 normalization / pointwise

原因：

- 先把接口稳定下来
- 后面不管走 Triton 还是 FlagTree，都不需要反复改模型代码

### 第二阶段：dense 路径优先走 Triton/FlagTree

对当前 example，先迁移：

- `DINEncoder`
- `MLP`
- 常见 reduce / pointwise / normalization

这是最容易先见效的部分。

### 第三阶段：单独攻 sparse/embedding

这是最难的一层，也是当前 example 是否能真正训练的决定项。

这里通常有三种处理方式：

1. 厂商提供 TorchRec/FBGEMM 等价能力
2. 改写 `EmbeddingGroup`，用 plain PyTorch / vendor embedding API 替换 TorchRec
3. 通过中间层提供一套等价 sparse lookup / jagged tensor 运行时

对 `multi_tower_din` 而言，第三阶段如果不解决，前两阶段只能让“部分算子迁移”成立，不能保证完整训练闭环。

## 最小可执行落地方案

如果你现在就要开始做，我建议按下面顺序推进：

1. 先在 `multi_tower_din` 上引入统一 operator 接口
2. 第一个替换目标选 `DINEncoder`，不要先碰 embedding
3. 用 PyTorch fallback 跑通
4. 再加 Triton 实现
5. 再把 Triton backend 替换成 FlagTree backend 做验证
6. 最后再处理 `EmbeddingGroup` 的 TorchRec/FBGEMM 依赖

这样能保证每一步都可回归，而不是一次性把模型、backend、稀疏栈全部推倒重来。

## 建议的目录改造

如果要做长期演进，我建议把仓库里的 operator 结构往下面这个方向收敛：

```text
tzrec/
  ops/
    din_attention.py
    mlp_fused.py
    embedding_lookup.py
    layer_norm.py
    position.py
    _pytorch/
    _triton/
    _flagtree/
    _vendor/
```

然后在 `tzrec/modules/sequence.py`、`tzrec/modules/mlp.py`、`tzrec/modules/embedding.py` 里统一只调 `tzrec/ops/*`。

这样：

- 写 Triton 时，落在 `_triton/`
- 接 FlagTree 时，落在 `_flagtree/`
- 调厂商原生库时，落在 `_vendor/`

## 对你当前任务的直接结论

以你跑通的 `multi_tower_din` example 为例：

- 如果芯片能比较完整地支持 Triton 或 Triton 兼容编译，那“直接写 Triton 替换 dense 热点 + 单独处理 embedding 路径”是可行的
- 如果你希望以后能支撑多家国产芯片，而不是只适配一家，那么“先抽统一 operator 层，再通过 FlagTree 这类中间层承接 backend”更合理
- 真正决定训练能否完整跑通的，不是 DIN attention，而是 `TorchRec + FBGEMM` 这条 sparse/embedding 链路

所以对这个 example，我的推荐不是“只选 Triton”或“只选中间层”，而是：

- 先做中间层抽象
- dense 算子优先走 Triton/FlagTree
- sparse/embedding 单独专项处理

## 参考资料

以下资料是我这次为这份方案额外查阅的公开资料：

- FlagTree GitHub: <https://github.com/FlagTree/flagtree>
- FlagGems GitHub: <https://github.com/FlagOpen/FlagGems>

我从这些公开说明中主要使用了两点：

- FlagTree 的公开定位是“fork 自 Triton 的多后端统一编译器”
- FlagGems 的公开定位强调“通过注册到 PyTorch 的 ATen backend，尽量不改上层 API”

上文里关于“FlagTree 更像编译后端，中间层无侵入替换往往还要配合 ATen 层”的表述，是基于这些资料做出的工程推断。
