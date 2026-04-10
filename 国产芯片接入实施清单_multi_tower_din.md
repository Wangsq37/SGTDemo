# TorchEasyRec 国产芯片接入实施清单

## 范围

本文是上一份方案文档的落地版，目标是把 `multi_tower_din_taobao_local.config` 这条链路拆成可执行任务。

示例范围：

- 仓库：`/home/azureuser/wsq/SGTDemo/torcheasyrec_demo/TorchEasyRec`
- example：`demo.sh`
- config：`multi_tower_din_taobao_local.config`

目标不是一次性改完所有模块，而是：

1. 先抽 operator 边界
2. 先迁移 dense 路径
3. 再专项处理 sparse/embedding 路径

## 总体实施路线

建议按四个阶段推进：

1. 基线冻结阶段
2. 中间层抽象阶段
3. dense 算子迁移阶段
4. sparse/embedding 迁移阶段

这四个阶段不要并行硬推。对这个 example，真正的关键路径是：

`MultiTowerDIN`
-> `DINEncoder`
-> `MLP`
-> `EmbeddingGroup`

## 阶段 0：基线冻结

### 目标

确保后续所有改动都有对照基线。

### 要保留的基线结果

你当前已经跑通的结果可以作为基线：

- train log
- eval log
- export log
- predict log
- `train_eval_result_v2.txt`
- `eval_result.txt`
- `predict_result/part-0.parquet`

### 基线检查项

建议固定下面这些检查点：

- 训练最终 step
- 最终 eval auc
- 最终 eval binary_cross_entropy
- export 是否成功生成 `scripted_model.pt`
- predict 是否成功输出 parquet

### 建议动作

1. 保留当前日志和产物目录
2. 记录当前 `dist_util.py` 单卡补丁
3. 后续每一阶段改动后都复跑这四步

## 阶段 1：中间层抽象

### 目标

不要让模型层直接决定使用 PyTorch、Triton、FlagTree 或厂商 backend。

先把 operator 边界抽出来。

### 当前 example 里优先抽象的 operator

优先级从高到低：

1. `DINEncoder` 的注意力计算
2. MLP 相关热点算子
3. 常见 normalization
4. embedding lookup 接口

### 建议新增的文件

建议在 `tzrec/ops/` 下新增：

- `tzrec/ops/din_attention.py`
- `tzrec/ops/mlp_fused.py`
- `tzrec/ops/embedding_lookup.py`
- `tzrec/ops/backend.py`

### 建议修改的文件

- `tzrec/modules/sequence.py`
- `tzrec/modules/mlp.py`
- `tzrec/modules/embedding.py`
- `tzrec/modules/utils.py`

### 建议接口设计

先不要把接口做大，优先做稳定最小集。

例如 `din_attention.py`：

```python
def din_attention(
    query,
    sequence,
    sequence_length,
    attn_mlp,
    attn_linear,
    backend="pytorch",
):
    ...
```

例如 `backend.py`：

```python
class OpBackend(str, Enum):
    PYTORCH = "pytorch"
    TRITON = "triton"
    FLAGTREE = "flagtree"
    VENDOR = "vendor"
```

### 这一阶段的完成标准

- `MultiTowerDIN` 业务逻辑不变
- `DINEncoder` 不再直接内联全部算子细节
- backend 选择集中在 `tzrec/ops/*`
- 当前 example 仍然能用纯 PyTorch 跑通 train/eval/export/predict

## 阶段 2：dense 算子迁移

## 2.1 DIN attention 迁移

### 目标

先迁移 `DINEncoder`，因为它是当前 example 最明显、最独立的热点模块。

### 当前落点

- `tzrec/modules/sequence.py`

### 建议拆分

把 `DINEncoder.forward()` 里的逻辑拆成：

1. query 对齐
2. attention input 构造
3. attention score 计算
4. mask + softmax
5. weighted sum

### 实施步骤

1. 抽 `pytorch_din_attention()`
2. 保持原逻辑不变，先只做函数搬运
3. 接入 `din_attention(..., backend="pytorch")`
4. 增加单测，确保输出与原始实现一致
5. 再增加 `triton_din_attention()` 占位实现
6. 最后再接 FlagTree backend

### 验证

- 单测：前向输出一致
- example：train/eval 指标基本一致
- export：TorchScript 不报错
- predict：产出 parquet

## 2.2 MLP 热点迁移

### 当前落点

- `tzrec/modules/mlp.py`
- `tzrec/modules/activation.py`

### 目标

把下面这几类模式逐步抽象出来：

- `linear + activation`
- `linear + activation + dropout`
- `linear + bn/ln`

### 实施步骤

1. 保持 `MLP` 对外接口不变
2. 在内部引入 `ops/mlp_fused.py`
3. 第一版只做 PyTorch 分发
4. 第二版再做 Triton/FlagTree 版本

### 注意

不要第一步就追求大一统 fused kernel。
先把调度边界抽清楚，比一上来优化更重要。

## 2.3 normalization 迁移

TorchEasyRec 已经有参考实现：

- `tzrec/ops/layer_norm.py`
- `tzrec/ops/_pytorch/pt_layer_norm.py`
- `tzrec/ops/_triton/triton_layer_norm.py`

### 建议动作

1. 先复用现有模式，不要重写规范
2. 后续新增 backend 时，沿用同样的入口分发方式

### 结果

这一块可以作为整个 operator dispatch 的模板。

## 阶段 3：FlagTree 中间层接入

### 目标

不是让业务模块直接调用 FlagTree，而是让 `tzrec/ops/*` 能选择 FlagTree backend。

### 建议目录

新增：

- `tzrec/ops/_flagtree/`

建议初期包含：

- `tzrec/ops/_flagtree/flagtree_din_attention.py`
- `tzrec/ops/_flagtree/flagtree_mlp.py`
- `tzrec/ops/_flagtree/flagtree_layer_norm.py`

### backend 接入方式

建议先采用显式配置，不要一开始就自动探测。

例如：

- 环境变量 `TZREC_OP_BACKEND=flagtree`
- 或 config 中加一层 backend 配置

### 推荐流程

1. 先让 PyTorch backend 作为默认
2. Triton backend 次之
3. FlagTree backend 作为实验开关
4. 每个 operator 都保留 fallback

### 这一阶段的完成标准

- 同一个 operator 入口可以切换 `PYTORCH/TRITON/FLAGTREE`
- `multi_tower_din` 不需要改模型业务代码
- backend 切换只影响 `tzrec/ops/*`

## 阶段 4：sparse/embedding 专项迁移

### 这是最难的部分

当前 example 的 `EmbeddingGroup` 依赖：

- `torchrec.modules.embedding_modules.EmbeddingBagCollection`
- `torchrec.modules.embedding_modules.EmbeddingCollection`
- `fbgemm`
- jagged tensor 相关语义

这部分不是简单写几个 Triton kernel 就能解决的。

### 实施建议

先做能力摸底，再决定路线。

### 路线 A：芯片环境已有 TorchRec/FBGEMM 等价支持

如果厂商已经提供：

- torchrec 可运行
- fbgemm 或等价库可运行
- jagged tensor 相关 op 可运行

那么：

- 只需要迁移 dense 路径
- sparse/embedding 保持原样

这是最省事的情况。

### 路线 B：没有完整 TorchRec/FBGEMM 支持

那就需要单独重构 `EmbeddingGroup`。

重点文件：

- `tzrec/modules/embedding.py`
- `tzrec/features/feature.py`
- `tzrec/datasets/data_parser.py`

### 建议的重构方向

先做“功能对齐版”，不要先追求性能。

也就是：

1. 用 plain PyTorch embedding / vendor embedding API 替换 TorchRec EBC/EC
2. 保留现有 feature grouping 语义
3. 保留 query/sequence 输出格式
4. 先让 train/eval/export/predict 重新闭环

### 不建议的做法

不建议一开始就同时做：

- TorchRec 替换
- jagged tensor 语义重写
- 编译后端切换
- 模型结构变更

这四件事同时做，问题会失控。

## 具体文件级实施清单

### 第一批文件

这些文件建议优先改：

- `TorchEasyRec/tzrec/modules/sequence.py`
- `TorchEasyRec/tzrec/modules/mlp.py`
- `TorchEasyRec/tzrec/modules/activation.py`
- `TorchEasyRec/tzrec/modules/utils.py`
- `TorchEasyRec/tzrec/ops/__init__.py`

### 第二批文件

这些文件在接入 backend 时改：

- `TorchEasyRec/tzrec/ops/layer_norm.py`
- `TorchEasyRec/tzrec/ops/position.py`
- `TorchEasyRec/tzrec/ops/_triton/*`
- 新增 `TorchEasyRec/tzrec/ops/_flagtree/*`

### 第三批文件

这些文件是 sparse/embedding 专项时才动：

- `TorchEasyRec/tzrec/modules/embedding.py`
- `TorchEasyRec/tzrec/datasets/data_parser.py`
- `TorchEasyRec/tzrec/features/feature.py`

### 尽量不要先动的文件

- `TorchEasyRec/tzrec/main.py`
- `TorchEasyRec/demo.sh`
- `TorchEasyRec/multi_tower_din_taobao_local.config`

原因很简单：

- 它们现在已经能稳定跑通
- 不是 operator 迁移的主要矛盾

## 推荐的任务拆分

### 任务 1：抽 backend 配置层

输出物：

- `tzrec/ops/backend.py`
- 统一 backend 枚举
- 统一 backend 获取逻辑

### 任务 2：抽 DIN attention operator

输出物：

- `tzrec/ops/din_attention.py`
- `pytorch_din_attention`
- `triton_din_attention`
- `flagtree_din_attention` 占位

### 任务 3：改 `DINEncoder`

输出物：

- `DINEncoder` 只负责组织张量
- 实际 operator 调到 `tzrec/ops/din_attention.py`

### 任务 4：抽 MLP operator

输出物：

- `tzrec/ops/mlp_fused.py`
- `MLP` 内部的 backend 分发

### 任务 5：接入 FlagTree backend

输出物：

- `tzrec/ops/_flagtree/*`
- backend 选择开关
- 文档说明

### 任务 6：sparse/embedding 方案评估

输出物：

- capability checklist
- 是否可继续用 TorchRec
- 是否必须替换 `EmbeddingGroup`

## 每个阶段的验证步骤

### 验证 1：单测级别

建议至少补：

- DIN attention 前向一致性
- MLP 前向一致性
- backend 切换后的数值误差边界

### 验证 2：example 级别

每次改完至少复跑：

1. `train_eval`
2. `eval`
3. `export`
4. `predict`

### 验证 3：结果级别

必须对比：

- 训练是否完成
- eval auc 是否接近
- export 是否成功
- predict 是否成功

## 时间顺序建议

推荐顺序：

1. 抽 backend 层
2. 抽 DIN attention
3. 改 DINEncoder
4. 跑通基线
5. 抽 MLP
6. 跑通基线
7. 接 Triton backend
8. 跑通基线
9. 接 FlagTree backend
10. 跑通基线
11. 最后处理 embedding

这个顺序的核心是：

- 先 easy path
- 后 hard path

对当前 example，embedding 永远排在后面。

## 风险清单

### 风险 1：只迁移 dense，example 仍然无法完整训练

原因：

- sparse/embedding 仍然卡在 TorchRec/FBGEMM

### 风险 2：训练能跑，导出失败

原因：

- 新 operator 不兼容 export/TorchScript

### 风险 3：导出成功，predict 失败

原因：

- 推理态 backend 行为和训练态不一致

### 风险 4：FlagTree backend 只覆盖部分 operator

原因：

- 当前 operator 抽象边界不完整

## 当前最推荐的第一步

如果现在马上开工，我建议第一步只做这三件事：

1. 新增 `tzrec/ops/backend.py`
2. 新增 `tzrec/ops/din_attention.py`
3. 修改 `tzrec/modules/sequence.py`，让 `DINEncoder` 走统一 operator

原因：

- 这是当前 example 改动最小、收益最高、回归最容易的一步
- 做完之后，不管你后面选 Triton 还是 FlagTree，路都打开了

## 交付物建议

建议最终至少形成下面这些交付物：

- 一份 operator 分层设计文档
- 一套 backend 配置机制
- DIN attention 的 `PYTORCH/TRITON/FLAGTREE` 三态实现
- MLP 的统一分发接口
- embedding 路径评估报告
- example 回归日志

## 简短结论

对你当前这个 `multi_tower_din` example，最合理的实施方式不是直接重写整个模型，而是：

- 先抽中间层
- 先改 `DINEncoder`
- 再改 `MLP`
- 最后单独解决 `EmbeddingGroup -> TorchRec -> FBGEMM`

真正的执行优先级是：

`DIN attention 抽象`
>`MLP 抽象`
>`backend 接入`
>`embedding 专项`
