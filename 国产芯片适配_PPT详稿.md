# 基于 FlagOS 的 TorchEasyRec 国产芯片适配实验 PPT 详稿

## 文档用途

这份文档不是普通方案说明，而是可直接用于制作 PPT 的完整讲稿底稿。

覆盖目标：

1. 讲清楚当前实验的全流程，以及人工处理当前实验的复杂性。
2. 说明这种适配方案为什么需要代码生成技术，以及大模型代码生成会如何帮助类似的国产芯片适配。
3. 提供一个可执行的“模拟代码生成方案”。

建议总页数：`22~28` 页。  
建议汇报时长：`25~35` 分钟。

---

## 一、演讲主线

本次汇报建议围绕一条非常清晰的主线展开：

`问题背景`
-> `为什么选 TorchEasyRec + MultiTowerDIN + MLP`
-> `两条实验路线分别是什么`
-> `具体改了哪里`
-> `实验怎么跑通`
-> `人工适配为什么复杂`
-> `为什么必须引入代码生成`
-> `大模型如何介入`
-> `如何设计一个模拟代码生成闭环`
-> `下一步如何从 PoC 走向平台化`

整场汇报要尽量避免“只讲概念，不讲代码边界”；也要避免“只讲代码细节，看不出业务价值”。  
所以建议每一部分都同时回答三个问题：

- 我们做了什么
- 为什么这样做
- 这件事如果纯人工继续推进，会卡在哪里

---

# PPT 逐页内容

---

## 第 1 页：标题页

### 标题

**基于 FlagOS 的 TorchEasyRec 国产芯片适配 PoC**  
**以 MLP 中 Perceptron 替换为例的可行性验证与代码生成展望**

### 副标题

- 实验框架：`TorchEasyRec`
- 适配对象：`MultiTowerDIN` 中的 dense 路径
- 实验路线：`FlagGems` / `FlagTree`
- 延伸主题：`国产芯片适配中的代码生成`

### 页内要点

- 当前两条实验方案均已完成并跑通
- 汇报重点不是“展示一个 patch”
- 而是回答“这种事情如何规模化做下去”

### 演讲话术

这次汇报不只展示一个实验结果，而是希望把问题说透。  
我们已经在 TorchEasyRec 上完成了两种适配路线的 PoC，并验证了 MLP 的 `Perceptron` 可以通过 `FlagGems` 和 `FlagTree` 两种方式接入。接下来更关键的问题是，如果要把这类工作扩展到更多模型、更多模块、更多芯片，单靠人工 patch 显然不可持续，因此需要引入代码生成，尤其是大模型辅助的代码生成。

---

## 第 2 页：汇报目录

### 目录

1. 实验背景与目标
2. 当前实验对象与替换边界
3. 两条 PoC 路线与实际落地点
4. 实验全流程
5. 人工适配复杂性分析
6. 为什么需要代码生成
7. 大模型代码生成如何介入
8. 模拟方案设计
9. 结论与下一步

### 演讲话术

前半部分讲“我们已经做了什么”，后半部分讲“为什么还不够，以及如何走向自动化”。

---

## 第 3 页：项目背景

### 标题

**为什么要做这个实验**

### 核心内容

- 国产芯片适配的真实难点，不在于“能不能写一个 kernel”
- 而在于：
  - 上层模型代码如何尽量少改
  - 中间层如何承接算子替换
  - 底层如何映射到不同芯片后端
- 需要找到一条既能验证技术可行性，又能沉淀通用方法论的路径

### 结合当前项目的实际背景

当前仓库中已经包含：

- `TorchEasyRec/`
- `FlagGems/`
- `FlagTree/`
- 多份中文分析与实施文档

说明本项目目标并不是“做单点 kernel 优化”，而是探索一条：

`推荐模型 -> 中间层 -> 国产芯片后端`

的贯通路径。

### 演讲话术

如果只是做一次性适配，人工改几个文件也能完成；但如果目标是形成面向多芯片、可复用、可扩展的适配能力，就必须研究一个更通用的架构问题。我们这次选 TorchEasyRec 做实验，就是为了在一个真实推荐模型框架中验证这种路径。

---

## 第 4 页：实验目标

### 标题

**本次 PoC 要验证什么**

### 三个核心目标

1. 验证 `TorchEasyRec` 的 `MLP Perceptron` 是否可以被替换，而不破坏原有训练流程。
2. 验证两种路线是否都成立：
   - `FlagGems` 算子替换路线
   - `FlagTree` 中间层桥接路线
3. 为后续“自动生成适配代码”建立最小闭环样本。

### 不在本次范围内的内容

- 不解决 `EmbeddingGroup`
- 不解决 `TorchRec`
- 不解决 `FBGEMM`
- 不尝试完成整个 sparse 路径国产化
- 不直接改整个 `MultiTowerDIN` 业务逻辑

### 演讲话术

这次实验是一个非常明确的 dense-path PoC。我们故意不碰最难的 sparse 路径，而是聚焦在最适合形成方法论的模块上，先回答“这条路是否可走通”。

---

## 第 5 页：为什么选 MultiTowerDIN，为什么先选 MLP

### 标题

**实验对象选择依据**

### 当前配置与模型

- 配置文件：`TorchEasyRec/multi_tower_din_taobao_local.config`
- 模型：`TorchEasyRec/tzrec/models/multi_tower_din.py`
- 序列模块：`TorchEasyRec/tzrec/modules/sequence.py`
- MLP 模块：`TorchEasyRec/tzrec/modules/mlp.py`

### 当前配置中的 MLP 命中点

在配置中可直接看到三处 MLP：

- `towers.mlp.hidden_units: [512, 256, 128]`
- `din_towers.attn_mlp.hidden_units: [256, 64]`
- `final.hidden_units: [64]`

### 选择 MLP 的原因

- MLP 命中范围明确
- 同一个模块可覆盖三处 dense 计算路径
- 相比 embedding / sparse 路径，依赖更少、边界更清晰
- 适合作为代码生成样本

### 演讲话术

MLP 是这次实验最有代表性的切入点。因为只改一个模块，就能同时覆盖 deep tower、DIN attention 内部的 `attn_mlp`、以及 final MLP。也就是说，它既足够真实，又不会一上来掉进整个推荐系统最难的 sparse 依赖泥潭。

---

## 第 6 页：当前模型链路图

### 标题

**从配置到算子调用的真实链路**

### 建议图示

建议画成一张自上而下的链路图：

`multi_tower_din_taobao_local.config`
-> `tzrec.train_eval`
-> `MultiTowerDIN`
-> `MLP / DINEncoder`
-> `Perceptron.forward`
-> `flagos.mlp_backend.perceptron_forward`
-> `PyTorch / FlagGems / FlagTree`

### 关键说明

实际代码中已经不是纯 PyTorch 直连：

- `TorchEasyRec/tzrec/modules/mlp.py`
- `Perceptron.forward()` 中调用 `flagos.mlp_backend.perceptron_forward`

这意味着当前仓库已经具备统一 backend 分发入口。

### 演讲话术

这是整场汇报最关键的一页之一。因为它说明我们不是在模型业务代码里到处写 if/else，而是在 `Perceptron` 这个稳定边界上插入统一 backend dispatch。这个边界一旦成立，后面无论走 FlagGems 还是 FlagTree，都可以复用这层结构。

---

## 第 7 页：两条适配路线概览

### 标题

**FlagGems vs FlagTree**

### FlagGems 路线

- 定位：算子替换
- 目标：尽量保留 PyTorch 代码写法
- 方式：让 perceptron 内部调用 FlagGems op
- 特征：更像“底层算子接管”

### FlagTree 路线

- 定位：中间层 + 编译/桥接
- 目标：插入一个稳定 middleware shim
- 方式：让 perceptron 先进入 bridge，再由 bridge 决定实际执行
- 特征：更像“可扩展的多后端承接层”

### 一句话对比

- `FlagGems` 更偏“算子库替换”
- `FlagTree` 更偏“中间层与多后端承接”

### 演讲话术

这两条路线都成立，但解决的问题层次不一样。FlagGems 更适合做接近 PyTorch operator 的接管，而 FlagTree 更适合做统一编译与桥接宿主。从规模化适配角度看，两者不是互斥关系，而是不同层次的能力。

---

## 第 8 页：FlagGems 方案的实际实现

### 标题

**PoC 路线 A：FlagGems 替换 MLP Perceptron**

### 当前代码落点

- 分发入口：`TorchEasyRec/flagos/mlp_backend.py`
- FlagGems 实现：
  - `TorchEasyRec/flagos/flaggems_impl/flaggems_mlp_backend.py`
  - `TorchEasyRec/flagos/flaggems_impl/flaggems_mlp.py`
- 运行脚本：`TorchEasyRec/demo_flaggems.sh`

### 关键实现思路

- `Perceptron.forward()` 不再直接执行 `self.perceptron(input)`
- 而是调用统一入口 `perceptron_forward`
- 当 backend 为 `flaggems` 时：
  - 解析 linear 权重与 bias
  - 将 activation 模块映射为 spec
  - 调用 `FlagGems` 的 `mm/addmm/relu/silu/gelu/...`
  - 自定义 autograd 完成 backward

### 这条路线验证了什么

- 业务层不需要重写 MLP 结构
- dense 路径可以被 FlagGems 接管
- 训练与评估可以继续跑通

### 演讲话术

FlagGems 方案的意义在于，它证明了我们不需要重写上层 MLP 算法逻辑，而是可以在 perceptron 这个边界上把 linear 与 activation 下沉到替代算子实现里。这条路线适合做更贴近算子层的无侵入替换。

---

## 第 9 页：FlagTree 方案的实际实现

### 标题

**PoC 路线 B：FlagTree 中间层桥接 MLP Perceptron**

### 当前代码落点

- 分发入口：`TorchEasyRec/flagos/mlp_backend.py`
- FlagTree perceptron backend：
  - `TorchEasyRec/flagos/flagtree_impl/flagtree_mlp_backend.py`
- FlagTree bridge：
  - `TorchEasyRec/flagos/flagtree_impl/flagtree_bridge.py`
- 说明文档：
  - `TorchEasyRec/FLAGTREE_INTEGRATION.md`
- 运行脚本：
  - `TorchEasyRec/demo_flagtree.sh`

### 关键实现思路

- `Perceptron.forward()` 先进入 middleware
- middleware 调用 `get_flagtree_bridge()`
- bridge 有三层可能：
  - 显式配置的真实 bridge
  - 默认 `FlagTreeTritonBridge`
  - `PytorchFlagTreeBridge` fallback

### 这条路线验证了什么

- MLP 的 backend 边界可以与底层厂商实现解耦
- bridge 协议可以稳定下来
- 后续可插入不同芯片厂商 bridge，而不需要反复修改业务层

### 演讲话术

FlagTree 方案更重要的不是“这次跑起来了”，而是它把“模型代码”和“厂商实现”分离开了。对规模化适配而言，这比单次替换更有价值，因为它允许我们未来把不同芯片的 bridge 作为插件接进来。

---

## 第 10 页：实验成功的直接证据

### 标题

**当前两种实验方案都已跑通**

### 可复现实验入口

- 基线脚本：`TorchEasyRec/demo.sh`
- FlagGems 脚本：`TorchEasyRec/demo_flaggems.sh`
- FlagTree 脚本：`TorchEasyRec/demo_flagtree.sh`

### 已有日志结果

FlagGems 训练日志：

- `TorchEasyRec/single_GPU_train_flaggems.log`
- 关键结束语：`Train and Evaluate Finished.`
- 末次评估结果：`auc:0.637610`

FlagTree 训练日志：

- `TorchEasyRec/single_GPU_train_flagtree.log`
- 关键结束语：`Train and Evaluate Finished.`
- 末次评估结果：`auc:0.637456`

基线导出与预测日志：

- `TorchEasyRec/single_GPU_export.log`
- `TorchEasyRec/single_GPU_predict.log`
- 关键结束语：`Predict Finished.`

### 演讲话术

这说明当前 PoC 不是停留在纸面设计，而是真正完成了可执行验证。两条 MLP 替换路线都可以保持训练闭环，且指标与基线接近，说明这种适配方式在工程上是可成立的。

---

## 第 11 页：实验全流程总览

### 标题

**从需求到跑通的全流程**

### 建议图示

可以画成 8 个阶段的流程图：

1. 选模型样本
2. 分析调用链
3. 确定替换边界
4. 设计 backend 分发接口
5. 分别接入 FlagGems / FlagTree
6. 处理训练、trace、导出兼容性
7. 跑通 train/eval/export/predict
8. 收集日志与结果，对比基线

### 演讲话术

这里最想强调的是，实验本身并不是“改一个 forward 函数”这么简单。它实际上是一个跨模型、跨框架、跨运行时的多阶段工程任务。后面讲人工复杂度时，我们会把这个流程拆开看。

---

## 第 12 页：阶段 1，人工分析调用链

### 标题

**阶段 1：定位真实改动边界**

### 当前实验中人工做了什么

- 分析配置文件，确认 active model
- 分析 `MultiTowerDIN` 初始化逻辑
- 找到 `DINEncoder` 和 `MLP` 的调用关系
- 识别当前 example 中 MLP 的 3 个命中点
- 判断先改 dense 路径，而不是 sparse 路径

### 实际涉及文件

- `TorchEasyRec/multi_tower_din_taobao_local.config`
- `TorchEasyRec/tzrec/models/multi_tower_din.py`
- `TorchEasyRec/tzrec/modules/sequence.py`
- `TorchEasyRec/tzrec/modules/mlp.py`
- `example_dependency_trace_multi_tower_din.md`

### 人工复杂性

- 推荐框架调用链长
- 配置驱动强
- 业务模块、模块工厂、底层算子之间存在多跳关系
- 不先把边界看清楚，后续会重复返工

### 演讲话术

第一层复杂性不是写代码，而是搞清楚应该改哪里。推荐系统代码经常是配置驱动、多层封装，如果没有完整依赖追踪，很容易一开始就改错层。

---

## 第 13 页：阶段 2，抽象统一 backend 边界

### 标题

**阶段 2：把 MLP 从“直接执行”改成“可分发执行”**

### 当前实验中的关键变化

原本：

- `Perceptron.forward()`
- 直接执行 `self.perceptron(input)`

现在：

- `Perceptron.forward()`
- 调用 `flagos.mlp_backend.perceptron_forward(...)`

### 这一步为什么重要

- 把业务模块和底层后端解耦
- 为不同 backend 提供统一入口
- 为后续代码生成提供稳定模板

### 人工复杂性

- 需要选择一个足够稳定的边界
- 既不能太高，避免把业务逻辑和后端耦死
- 也不能太低，否则每个子算子都要单独替换

### 演讲话术

如果没有这一层统一入口，后面每扩一个 backend，就要直接改模型代码。这不仅不优雅，而且不可规模化。真正有价值的工程动作，是先把可变部分隔离出来。

---

## 第 14 页：阶段 3，接入 FlagGems

### 标题

**阶段 3：算子替换路线的人工工作**

### 需要人工完成的任务

- 检测 FlagGems 是否可用
- 明确支持哪些 activation
- 解析 linear、bias、post_modules
- 将 `nn.Module` 序列映射到 activation spec
- 用 FlagGems op 实现 forward
- 自定义 backward
- 处理输入维度与 dtype/device 约束

### 当前 PoC 的支持范围

- 输入维度：`2D/3D`
- 主要 activation：
  - `ReLU`
  - `SiLU`
  - `GELU`
  - `Identity`

### 人工复杂性

- 不是简单 `with use_gems():`
- 真正要做算子映射、梯度逻辑、异常处理、fallback 设计
- 每多一个 activation / layout / dtype，代码都要扩一轮

### 演讲话术

很多时候会低估 FlagGems 路线的工作量，以为只要引入一个上下文管理器就够了。但一旦要真正稳定用于训练，就要处理 autograd、算子支持范围、报错信息、fallback 逻辑，这些都需要人工逐项实现。

---

## 第 15 页：阶段 4，接入 FlagTree

### 标题

**阶段 4：中间层桥接路线的人工工作**

### 需要人工完成的任务

- 定义 bridge 协议
- 定义 perceptron forward/backward 的输入输出契约
- 设计 bridge 的加载方式
- 支持默认 bridge 与 fallback bridge
- 支持 strict mode
- 处理 runtime 检测与环境变量
- 为未来厂商 bridge 预留扩展点

### 当前桥接层的意义

`TorchEasyRec/flagos/flagtree_impl/flagtree_bridge.py` 实际定义了：

- bridge 选择逻辑
- PyTorch fallback bridge
- 基于 Triton 的默认 bridge
- 自定义 bridge 的加载方式

### 人工复杂性

- 这不只是写一个 kernel
- 而是在定义“中间层标准”
- 一旦协议设计不稳，后面每接一家芯片都要推倒重来

### 演讲话术

FlagTree 路线最大的难点不在算子本身，而在接口抽象。因为这一步决定了未来的厂商接入成本。如果协议设计不好，今天省下来的工作，后面会成倍返还。

---

## 第 16 页：阶段 5，训练、导出、预测兼容

### 标题

**阶段 5：不是跑通训练就结束了**

### 当前实验的真实验收标准

- `train` 跑通
- `eval` 跑通
- `export` 跑通
- `predict` 跑通

### 为什么这是复杂点

- eager 模式能跑，不代表 trace/script 一定能跑
- export 阶段与 train 阶段约束不同
- predict 阶段又涉及模型产物、脚本化、输入格式兼容

### 当前代码已经体现出的兼容意识

`TorchEasyRec/tzrec/modules/mlp.py` 中：

- `torch.jit.is_scripting()`
- `is_fx_tracing()`

遇到这些场景会回退到原始 `self.perceptron(input)` 路径。

### 演讲话术

真实工程里，“训练跑起来了”远远不够。只要 export 或 predict 断掉，业务上就不可用。所以适配工作必须从一开始就把多阶段兼容性考虑进去。

---

## 第 17 页：人工复杂性总结

### 标题

**为什么说当前实验人工处理复杂**

### 建议分四类来讲

#### 1. 理解复杂

- 需要理解配置、模型、模块、backend、runtime 多层关系

#### 2. 改造复杂

- 需要同时改 dispatch、算子实现、bridge、脚本、环境变量

#### 3. 验证复杂

- 需要验证 train/eval/export/predict 全链路

#### 4. 迁移复杂

- 一个 MLP 跑通，不代表 DIN attention、LayerNorm、Embedding 等自动成立

### 总结句

当前实验的难点，不是“缺少一段代码”，而是“适配工作天然是跨层、跨文件、跨约束的组合问题”。

### 演讲话术

这就是为什么我们不能把国产芯片适配简单理解成“找个工程师写 patch”。它本质上更像一个多阶段工程拼装问题，而不是单函数修改问题。

---

## 第 18 页：为什么需要代码生成

### 标题

**从一次性 PoC 到规模化适配，必须引入代码生成**

### 核心论点

如果后面还要继续适配：

- 更多模型
- 更多模块
- 更多 activation/fused pattern
- 更多芯片 backend

那么纯人工方式会遇到三个根本问题：

1. 重复劳动过多
2. 接口风格难统一
3. 漏测、漏改、漏 fallback 风险高

### 适合代码生成的原因

- 适配代码高度模式化
- 文件改动位置相对固定
- 接口结构可模板化
- 很多逻辑是“识别模式 -> 套用桥接骨架 -> 补全约束”

### 演讲话术

一旦适配任务开始规模化，人力最大的消耗不是想不出方案，而是不断重复做类似的改造。只要任务具有稳定模式，就适合引入代码生成。

---

## 第 19 页：哪些部分最适合代码生成

### 标题

**国产芯片适配中，可模板化生成的代码类型**

### 第一类：backend dispatch 骨架

- backend 枚举
- 环境变量读取
- backend resolve 逻辑
- fallback 逻辑

### 第二类：模块 shim

- perceptron shim
- attention shim
- layernorm shim
- fused op shim

### 第三类：bridge 协议代码

- `forward/backward` 契约
- runtime 检测
- bridge 加载器
- strict mode

### 第四类：模块到 spec 的映射代码

- activation spec
- shape 约束
- dtype 检查
- layout 检查

### 第五类：验证脚本与测试代码

- demo 脚本
- smoke test
- 一致性测试
- 日志检查脚本

### 演讲话术

适配工作里真正值得代码生成的，不是最底层最难的厂商 kernel 本身，而是中间大量重复的胶水代码、协议代码、校验代码和验证代码。这些部分数量多、重复强、最容易出现低级错误。

---

## 第 20 页：为什么是大模型代码生成，而不是普通模板引擎

### 标题

**模板能解决一部分，但不够**

### 模板引擎能做的

- 生成固定文件骨架
- 替换变量
- 批量复制样板

### 模板引擎做不到的

- 理解现有代码结构
- 自动选择替换边界
- 从模块代码中识别 pattern
- 根据 activation / dtype / tracing 约束自动补全
- 结合日志与错误修复代码

### 大模型的优势

- 能读代码
- 能做模式抽象
- 能跨文件补丁生成
- 能根据失败日志继续迭代
- 能生成“桥接代码 + 测试代码 + 运行脚本”一整套改动

### 演讲话术

普通模板适合做已知答案的批量复制，而国产芯片适配经常是“半结构化问题”。它既有稳定模式，又有具体上下文差异。大模型恰好适合处理这种介于模板化和人工开发之间的区域。

---

## 第 21 页：大模型在这类任务中的角色定位

### 标题

**大模型不是替代专家，而是放大专家**

### 建议定位

大模型在适配流程中可以承担：

1. 代码理解器
2. 适配骨架生成器
3. bridge 草稿生成器
4. 测试与脚本生成器
5. 错误日志修复助手

### 仍需人工把关的部分

- 最终架构边界
- 芯片特定语义
- 性能调优策略
- 生产级稳定性验收

### 演讲话术

这里不能把大模型说成万能。它最适合承担的是高重复、高模式化、高上下文耦合的开发工作，把专家从大量胶水代码中解放出来，让专家专注于真正有硬件含量和架构价值的部分。

---

## 第 22 页：面向当前实验的代码生成目标

### 标题

**如果让大模型处理这次实验，它应该产出什么**

### 期望输出

给定：

- 当前模型代码
- 当前 config
- 当前目标模块 `MLP/Perceptron`
- 指定路线 `FlagGems` 或 `FlagTree`

大模型应自动生成：

1. backend 分发文件
2. backend 实现文件
3. bridge 文件或 bridge stub
4. 对 `mlp.py` 的补丁
5. demo 脚本
6. smoke test
7. 一致性验证说明

### 更高一级的目标

不只是生成代码，而是生成一套“可运行、可验证、可失败回滚”的改造包。

### 演讲话术

对这类任务，真正有价值的不是让大模型吐出几段代码，而是让它生成一套结构完整的改造结果，并且知道哪些地方要保守 fallback，哪些地方要严格 fail fast。

---

## 第 23 页：模拟方案总览

### 标题

**模拟代码生成方案设计**

### 目标

不直接连接真实厂商编译器平台，也能模拟“代码生成辅助国产芯片适配”的闭环。

### 模拟闭环的 6 个步骤

1. 输入代码仓与适配目标
2. 自动分析调用链与模块边界
3. 自动生成适配补丁
4. 自动运行 smoke test
5. 自动分析日志与错误
6. 自动迭代补丁直到跑通

### 这套方案的意义

- 可快速验证代码生成能力是否有用
- 不依赖真实芯片环境也能验证大部分工作流
- 可先从 `MLP` 扩到 `DIN attention`

### 演讲话术

这里的“模拟”不是做 PPT 式假设，而是搭一个最小可运行的 agent workflow。即使没有最终厂商环境，也可以把大部分适配工作自动化起来。

---

## 第 24 页：模拟方案输入设计

### 标题

**输入给代码生成系统的内容**

### 输入 1：代码上下文

- `tzrec/modules/mlp.py`
- `tzrec/modules/sequence.py`
- `tzrec/models/multi_tower_din.py`
- `multi_tower_din_taobao_local.config`

### 输入 2：适配目标

- 目标模块：`Perceptron`
- 目标路线：`FlagGems` 或 `FlagTree`
- 目标芯片 backend：如 `ascend / iluvatar / mthreads / xpu`

### 输入 3：约束条件

- 不破坏 train/eval/export/predict
- tracing/script 下必须可 fallback
- 先支持 `ReLU/SiLU/GELU`
- 优先支持 `2D/3D` 输入

### 输入 4：输出格式要求

- 生成 patch
- 生成脚本
- 生成测试
- 生成说明文档

### 演讲话术

代码生成不是一句“帮我改一下”就能稳定完成的任务。必须把目标模块、适配路线、支持边界、兼容性要求、输出格式都结构化给出来，这样大模型才更像一个受约束的工程代理。

---

## 第 25 页：模拟方案输出设计

### 标题

**代码生成系统应输出哪些工件**

### 输出清单

- `backend.py`
- `mlp_backend.py`
- `flaggems_mlp_backend.py` 或 `flagtree_mlp_backend.py`
- `flagtree_bridge.py` 或 bridge stub
- 对 `mlp.py` 的 patch
- `demo_*.sh`
- `test_*.py`
- `README/集成说明`

### 输出的质量要求

- 文件职责清晰
- fallback 明确
- 环境变量集中
- 报错信息可定位
- 测试最少覆盖：
  - forward 一致性
  - backward 一致性
  - 脚本可执行性

### 演讲话术

如果输出只有一个 patch，那还不够。因为适配是一个系统性任务，需要代码、脚本、测试、说明共同组成闭环。代码生成系统也必须面向这个闭环来设计。

---

## 第 26 页：模拟执行流程

### 标题

**一个可落地的 Agent 式执行流程**

### 建议流程

#### Step 1：仓库扫描

- 找配置
- 找模型入口
- 找目标模块
- 找已有 backend 基础设施

#### Step 2：边界识别

- 判断改 `MLP`、`DIN attention` 还是其他模块
- 判断是否已有 dispatch 层可复用

#### Step 3：补丁生成

- 生成 backend 分发代码
- 生成 route-specific backend 实现
- 修改目标模块调用入口

#### Step 4：测试生成

- 单元测试
- smoke run 脚本
- 日志关键字断言

#### Step 5：执行与反馈

- 运行脚本
- 解析报错
- 自动修复一轮或多轮

#### Step 6：输出报告

- 改了哪些文件
- 支持范围是什么
- 哪些地方仍 fallback
- 哪些问题尚未解决

### 演讲话术

这个流程和我们人工做的事是高度同构的。也正因为同构，所以非常适合交给大模型来承担第一轮甚至第二轮的工程化生成工作。

---

## 第 27 页：一个具体的模拟 Prompt 方案

### 标题

**可直接落地的 Prompt/任务模板**

### 示例任务描述

```text
你需要在 TorchEasyRec 中为 tzrec/modules/mlp.py 的 Perceptron 增加国产芯片适配后端分发能力。

要求：
1. 不改变 MLP 对外接口。
2. 在 Perceptron.forward 中引入统一 backend dispatch。
3. 支持两种路线之一：
   - FlagGems 算子替换
   - FlagTree bridge 中间层
4. tracing / scripting 场景必须安全 fallback。
5. 先支持 ReLU / SiLU / GELU / Identity。
6. 输出：
   - 需要新增的文件
   - 需要修改的文件
   - demo 脚本
   - 最小测试代码
   - 风险说明
```

### 为什么这类 Prompt 有效

- 目标清晰
- 边界清晰
- 约束清晰
- 输出格式清晰

### 演讲话术

如果要把这件事平台化，Prompt 其实就相当于一份结构化任务单。任务单越结构化，大模型输出就越稳定，后续也越容易接入自动验证链路。

---

## 第 28 页：从模拟走向真实平台的路线图

### 标题

**如何从单次实验走向适配平台**

### 第一阶段：单模块生成

- 先覆盖 `MLP`
- 再覆盖 `DIN attention`
- 再覆盖 `LayerNorm / activation / fused dense op`

### 第二阶段：多 backend 生成

- 生成 `FlagGems` 路线
- 生成 `FlagTree` 路线
- 生成厂商 bridge stub

### 第三阶段：验证自动化

- 自动跑 `train/eval/export/predict`
- 自动比对精度
- 自动收集日志

### 第四阶段：知识积累

- 沉淀适配模板库
- 沉淀模块 pattern 库
- 沉淀芯片约束知识库

### 演讲话术

真正的价值不在于“以后每次都让大模型从零生成”，而在于把每次成功适配的经验都反哺为模板、知识和约束，让后续生成越来越稳。

---

## 第 29 页：结论

### 标题

**结论**

### 核心结论 1

当前实验已经验证：

- `TorchEasyRec` 的 `MLP Perceptron` 可以作为国产芯片适配的有效切入点
- `FlagGems` 和 `FlagTree` 两条路线都可以跑通

### 核心结论 2

当前实验也同时暴露出：

- 人工适配是跨层、跨文件、跨运行阶段的复杂工程问题
- 单次人工 patch 可以做 PoC，但不适合规模化复制

### 核心结论 3

因此下一阶段的重点应该是：

- 不是继续手工堆 patch
- 而是构建“代码生成辅助适配”的能力

### 演讲话术

这次实验最有价值的地方，不是证明某一个 backend 能跑，而是证明这类适配任务已经足够模式化，可以开始用代码生成来放大研发效率。

---

## 第 30 页：下一步建议

### 标题

**建议的下一步工作**

### 建议 1

把当前 `MLP` PoC 进一步整理为标准样例：

- 输入
- patch
- 测试
- 日志
- 结果

### 建议 2

扩展第二个样例模块：

- `DIN attention`

### 建议 3

搭一个最小 agent workflow：

- 扫描代码
- 生成 patch
- 执行脚本
- 读取日志
- 自动修复

### 建议 4

建立适配知识库：

- 模块 pattern
- backend pattern
- tracing/export 兼容 pattern
- 常见失败模式

### 演讲话术

只要再做 2 到 3 个模块样例，这件事就可以从“单点试验”转成“具备平台化雏形的方法论”。

---

# 二、可直接放进 PPT 的图示建议

## 图 1：总体架构图

建议画成四层：

- 业务模型层：`MultiTowerDIN / DINEncoder / MLP`
- 统一算子/中间层：`flagos.mlp_backend`
- 路线层：
  - `FlagGems perceptron backend`
  - `FlagTree bridge`
- 芯片后端层：`vendor runtime / compiler / kernel`

适合放在第 6 页或第 7 页。

## 图 2：当前 MLP 命中点图

画成模型结构图，标出三处：

- deep tower MLP
- DIN attention 内部 attn_mlp
- final MLP

适合放在第 5 页。

## 图 3：人工适配流程图

阶段如下：

- 分析配置
- 找模块
- 抽边界
- 写 backend
- 写 bridge
- 写脚本
- 跑训练
- 查日志
- 修补丁

适合放在第 11 页。

## 图 4：代码生成闭环图

建议画成 Agent 循环：

- 输入任务
- 分析代码
- 生成补丁
- 执行测试
- 解析报错
- 自动迭代

适合放在第 23 页或第 26 页。

---

# 三、可直接放进 PPT 的关键代码片段建议

## 代码片段 1：MLP 的统一分发入口

建议展示 `TorchEasyRec/tzrec/modules/mlp.py` 中这段逻辑的思想：

```python
if torch.jit.is_scripting() or is_fx_tracing():
    return self.perceptron(input)
return perceptron_forward(
    input,
    linear=self.perceptron[0],
    post_modules=self.perceptron[1:],
)
```

讲解重点：

- tracing/script 保护
- eager 模式下进入 backend dispatch
- 这就是适配边界

## 代码片段 2：统一 backend 选择逻辑

建议展示 `TorchEasyRec/flagos/backend.py` 的思想：

```python
if is_flaggems_available():
    return OpBackend.FLAGGEMS
if is_flagtree_configured():
    return OpBackend.FLAGTREE
return OpBackend.PYTORCH
```

讲解重点：

- 后端切换可配置
- 基线 fallback 明确
- 后续容易扩展更多 backend

## 代码片段 3：FlagTree bridge 协议

建议展示接口而不是长实现：

```python
class FlagTreeBridge(Protocol):
    def perceptron_forward(...):
        ...
    def perceptron_backward(...):
        ...
```

讲解重点：

- 真正重要的是协议
- 协议稳定后，厂商 bridge 才能插拔

---

# 四、答辩时可能会被问到的问题与回答建议

## 问题 1：为什么不直接从 embedding 或 TorchRec 开始

建议回答：

因为这次目标是验证“适配路径是否成立”，不是一次性解决全栈国产化。`MLP` 是 dense 路径里边界最清晰、最适合形成方法论的模块，先从这里做 PoC，风险最可控，也最容易沉淀成自动生成样本。

## 问题 2：为什么两条路线都要做

建议回答：

因为它们代表两种不同层次的适配思想。`FlagGems` 更接近算子替换，`FlagTree` 更接近中间层承接。只有两条路线都验证过，后面讨论平台化和代码生成时，结论才更稳。

## 问题 3：为什么说需要代码生成，人工继续做不行吗

建议回答：

人工当然能继续做，但成本会迅速失控。因为这类任务大量包含跨文件胶水代码、bridge 代码、测试脚本、fallback 逻辑，这些都高度重复。代码生成不是为了替代专家，而是为了把专家从重复劳动中解放出来。

## 问题 4：大模型真的能做这种事吗

建议回答：

它不适合直接取代芯片专家去做底层极致优化，但非常适合做：

- 代码理解
- 模式抽取
- 骨架生成
- 跨文件 patch
- 测试补全
- 日志驱动修复

这正好覆盖了当前适配工作中重复度最高的部分。

## 问题 5：模拟方案为什么有意义

建议回答：

因为在没有完整厂商环境的情况下，仍然可以把 70% 到 80% 的工程工作流自动化起来，包括扫描、补丁、脚本、测试和错误迭代。只要这个闭环成立，后面再接入真实硬件环境就是增量问题。

---

# 五、最后一页可直接念的总结稿

如果需要最后一页有一段完整总结，可以直接使用下面这段：

> 这次实验的价值，不只是在 TorchEasyRec 上用 FlagGems 和 FlagTree 成功替换了 MLP 中的 Perceptron，更重要的是把国产芯片适配这件事拆解成了一个可分析、可复用、可自动化的工程问题。  
> 当前 PoC 已经证明，推荐模型中的 dense 路径可以通过统一 backend 边界承接多种适配路线；但同时也证明，纯人工方式难以支持后续规模化扩展。  
> 因此，下一阶段最关键的方向，不是继续手工堆更多 patch，而是围绕现有 PoC 建立代码生成辅助适配能力，让大模型参与调用链分析、补丁生成、bridge 生成、测试生成和日志驱动修复，逐步把单次实验沉淀成平台化能力。

---

# 六、补充备注

## 这份 PPT 详稿中引用到的关键仓库事实

- 当前模型配置：`TorchEasyRec/multi_tower_din_taobao_local.config`
- 当前模型入口：`TorchEasyRec/tzrec/models/multi_tower_din.py`
- 当前 MLP 替换点：`TorchEasyRec/tzrec/modules/mlp.py`
- 当前 backend 统一入口：`TorchEasyRec/flagos/mlp_backend.py`
- 当前 FlagGems 实现：`TorchEasyRec/flagos/flaggems_impl/*`
- 当前 FlagTree 实现：`TorchEasyRec/flagos/flagtree_impl/*`
- 当前 FlagTree 集成说明：`TorchEasyRec/FLAGTREE_INTEGRATION.md`
- 当前运行脚本：
  - `TorchEasyRec/demo_flaggems.sh`
  - `TorchEasyRec/demo_flagtree.sh`
- 当前成功日志：
  - `TorchEasyRec/single_GPU_train_flaggems.log`
  - `TorchEasyRec/single_GPU_train_flagtree.log`
  - `TorchEasyRec/single_GPU_export.log`
  - `TorchEasyRec/single_GPU_predict.log`

## 使用建议

如果你要真正开始做 PPT，建议直接从这份文档中抽取：

- 第 1 到第 10 页：讲实验事实
- 第 11 到第 17 页：讲人工复杂性
- 第 18 到第 28 页：讲代码生成与模拟方案
- 第 29 到第 30 页：讲结论与规划

如果时间不够，可以压缩成 15 页版本：

- 删掉部分分阶段页
- 保留“全流程”“人工复杂性”“代码生成必要性”“模拟方案”“结论”五个核心部分

