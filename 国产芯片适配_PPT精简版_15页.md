# 国产芯片适配 PPT 精简版（15 页）

## 使用说明

这份文档从详稿中压缩出一个更适合 `15 页左右` 汇报的版本。  
适合场景：

- 汇报时间只有 `15~20` 分钟
- 希望信息密度高，不展开过多细节
- 重点突出“实验做了什么、难点是什么、为什么要引入代码生成”

---

## 第 1 页：标题页

### 标题

**基于 FlagOS 的 TorchEasyRec 国产芯片适配 PoC**  
**以 MLP Perceptron 替换为例的可行性验证与代码生成展望**

### 副标题

- 实验框架：`TorchEasyRec`
- 适配路线：`FlagGems / FlagTree`
- 目标：验证可行性并沉淀自动化方向

---

## 第 2 页：汇报目标

### 核心回答三个问题

1. 当前实验是怎么做的，为什么说流程复杂。
2. 为什么这类适配不能长期靠人工 patch。
3. 大模型代码生成如何帮助国产芯片适配。

---

## 第 3 页：实验对象与边界

### 选型

- 模型配置：`TorchEasyRec/multi_tower_din_taobao_local.config`
- 模型入口：`tzrec/models/multi_tower_din.py`
- 核心模块：`tzrec/modules/mlp.py`

### 本次只验证 dense 路径

- `deep tower MLP`
- `DIN attention` 内部 `attn_mlp`
- `final MLP`

### 本次不做

- `EmbeddingGroup`
- `TorchRec`
- `FBGEMM`
- sparse 全链路国产化

---

## 第 4 页：为什么先选 MLP

### 原因

- 只改一个模块就能覆盖 3 个命中点
- dense 路径边界清晰
- 依赖少于 embedding/sparse 路径
- 最适合做第一层 PoC 和代码生成样本

### 配置中的 3 处命中

- `towers.mlp.hidden_units: [512, 256, 128]`
- `din_towers.attn_mlp.hidden_units: [256, 64]`
- `final.hidden_units: [64]`

---

## 第 5 页：当前改造的核心思路

### 关键变化

原来：

- `Perceptron.forward()` 直接执行 `self.perceptron(input)`

现在：

- `Perceptron.forward()` 调用 `flagos.mlp_backend.perceptron_forward(...)`

### 含义

- 在 `Perceptron` 建立统一 backend 边界
- 业务模块不直接感知底层后端
- 后续可接 `PyTorch / FlagGems / FlagTree`

---

## 第 6 页：路线 A，FlagGems

### 定位

- 算子替换路线
- 目标是尽量保留 PyTorch 代码写法

### 当前代码落点

- `TorchEasyRec/flagos/mlp_backend.py`
- `TorchEasyRec/flagos/flaggems_impl/flaggems_mlp_backend.py`
- `TorchEasyRec/flagos/flaggems_impl/flaggems_mlp.py`
- `TorchEasyRec/demo_flaggems.sh`

### 关键点

- linear/activation 被映射到 FlagGems op
- 自定义 autograd 处理 backward
- 适合做算子层接管

---

## 第 7 页：路线 B，FlagTree

### 定位

- 中间层桥接路线
- 强调 bridge 与多 backend 承接

### 当前代码落点

- `TorchEasyRec/flagos/flagtree_impl/flagtree_mlp_backend.py`
- `TorchEasyRec/flagos/flagtree_impl/flagtree_bridge.py`
- `TorchEasyRec/FLAGTREE_INTEGRATION.md`
- `TorchEasyRec/demo_flagtree.sh`

### 关键点

- perceptron 先进入 shim
- shim 再选择真实 bridge 或 fallback bridge
- 适合未来接入不同芯片厂商 bridge

---

## 第 8 页：实验结果

### 两条路线都已跑通

FlagGems：

- 日志：`TorchEasyRec/single_GPU_train_flaggems.log`
- 结束语：`Train and Evaluate Finished.`
- 末次 `auc:0.637610`

FlagTree：

- 日志：`TorchEasyRec/single_GPU_train_flagtree.log`
- 结束语：`Train and Evaluate Finished.`
- 末次 `auc:0.637456`

### 基线导出与预测也有现成日志

- `TorchEasyRec/single_GPU_export.log`
- `TorchEasyRec/single_GPU_predict.log`

---

## 第 9 页：实验全流程

### 可概括为 8 步

1. 选模型样本
2. 分析配置与调用链
3. 确定替换边界
4. 设计 backend dispatch
5. 接入 FlagGems / FlagTree
6. 处理 tracing/export 兼容
7. 跑通训练与验证
8. 收集日志与结果

### 结论

这不是“改一个 forward”这么简单，而是一个跨层工程过程。

---

## 第 10 页：人工复杂性

### 复杂性来自四类问题

1. 理解复杂  
需要同时看配置、模型、模块、backend、runtime。

2. 改造复杂  
要改 dispatch、backend、bridge、脚本、环境变量。

3. 验证复杂  
不能只看 train，还要看 eval/export/predict。

4. 迁移复杂  
一个 MLP 跑通，不代表其他模块自动成立。

---

## 第 11 页：为什么必须引入代码生成

### 如果继续扩展，会遇到的问题

- 重复劳动太多
- 接口风格难统一
- 漏改、漏测、漏 fallback 风险高

### 适配代码的特点

- 高度模式化
- 文件改动位置固定
- 接口结构可模板化
- 适合“识别模式 -> 生成骨架 -> 自动验证”

---

## 第 12 页：哪些部分最适合自动生成

### 五类最适合生成的代码

1. backend dispatch 骨架
2. 模块 shim
3. bridge 协议代码
4. activation/spec 映射代码
5. 测试脚本与 smoke run 脚本

### 重点

最值得自动化的不是最底层 kernel，而是大量重复的中间胶水代码。

---

## 第 13 页：为什么是大模型，而不是普通模板

### 模板的局限

- 只能复制已知样板
- 不理解当前代码结构
- 不能根据日志修复

### 大模型的优势

- 能读代码
- 能跨文件生成 patch
- 能结合上下文补全约束
- 能生成测试与脚本
- 能基于错误日志迭代修复

---

## 第 14 页：模拟代码生成方案

### 建议的最小闭环

1. 输入代码仓与适配目标
2. 自动分析调用链与边界
3. 自动生成 backend/bridge/patch
4. 自动运行 smoke test
5. 自动分析报错
6. 自动修复并迭代

### 模拟方案价值

- 不依赖真实厂商环境，也能先验证工作流
- 可以从 `MLP` 扩展到 `DIN attention`

---

## 第 15 页：结论与下一步

### 结论

- 当前实验已经证明 `MLP Perceptron` 是一个有效切入点
- `FlagGems` 和 `FlagTree` 两条路线都可跑通
- 人工方式适合 PoC，但不适合规模化扩展
- 下一阶段重点应转向代码生成辅助适配

### 下一步建议

1. 把当前 `MLP` PoC 沉淀成标准样例
2. 再扩一个 `DIN attention` 样例
3. 搭一个最小 agent workflow
4. 建立适配知识库与模板库

