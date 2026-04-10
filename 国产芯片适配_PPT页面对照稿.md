# 国产芯片适配 PPT 页面对照稿

## 使用说明

这份文档用于直接制作 PPT。  
每页只保留 `3~5` 个 bullet，尽量适合直接贴到幻灯片里。

如果需要完整讲稿，请配合：

- `国产芯片适配_PPT详稿.md`
- `国产芯片适配_PPT精简版_15页.md`

---

## 第 1 页：标题页

- 基于 FlagOS 的 TorchEasyRec 国产芯片适配 PoC
- 以 MLP Perceptron 替换为例
- 已验证 `FlagGems` 与 `FlagTree` 两条路线
- 进一步讨论代码生成如何规模化支持适配

---

## 第 2 页：汇报目标

- 讲清当前实验全流程
- 说明人工适配为何复杂
- 回答为什么需要代码生成
- 给出一个可落地的模拟方案

---

## 第 3 页：实验对象

- 框架：`TorchEasyRec`
- 配置：`multi_tower_din_taobao_local.config`
- 模型：`MultiTowerDIN`
- 切入模块：`MLP / Perceptron`

---

## 第 4 页：为什么选 MLP

- 一个模块覆盖 3 个 dense 命中点
- deep tower、DIN attention 内部、final MLP 全部涉及
- dense 路径边界清晰，适合作为 PoC
- 比 sparse/embedding 路径更适合先做方法验证

---

## 第 5 页：本次实验边界

- 只验证 dense 路径国产芯片适配
- 不改 `EmbeddingGroup / TorchRec / FBGEMM`
- 不尝试一次性解决全栈国产化
- 目标是先验证“路径是否成立”

---

## 第 6 页：核心改造思路

- 在 `Perceptron.forward()` 建立统一 backend 入口
- 业务层不直接绑定具体后端
- 通过 `flagos.mlp_backend.perceptron_forward` 分发
- 后续可接 `PyTorch / FlagGems / FlagTree`

---

## 第 7 页：总体链路

- 配置驱动模型实例化
- `MultiTowerDIN` 调用 `MLP / DINEncoder`
- `MLP` 内部调用 `Perceptron.forward()`
- `Perceptron` 进入统一 backend dispatch
- 底层再路由到不同适配实现

---

## 第 8 页：路线 A，FlagGems

- 定位：算子替换路线
- 尽量保留 PyTorch 上层写法
- 将 linear/activation 映射到 FlagGems op
- 当前已落地到 `flagos/flaggems_impl/*`

---

## 第 9 页：路线 B，FlagTree

- 定位：中间层桥接路线
- 重点是 bridge 与多 backend 承接
- `Perceptron` 先进入 shim，再调用 bridge
- 当前已落地到 `flagos/flagtree_impl/*`

---

## 第 10 页：当前实验结果

- `FlagGems` 训练链路已跑通
- `FlagTree` 训练链路已跑通
- 两条路线末次 AUC 接近
- 说明 MLP 替换路径在工程上成立

---

## 第 11 页：关键证据

- `single_GPU_train_flaggems.log`
- `single_GPU_train_flagtree.log`
- `single_GPU_export.log`
- `single_GPU_predict.log`
- 关键结束语：`Train and Evaluate Finished.` / `Predict Finished.`

---

## 第 12 页：实验全流程

- 分析配置与调用链
- 定位真实替换边界
- 抽象统一 backend 接口
- 分别接入 FlagGems / FlagTree
- 跑通 train/eval/export/predict

---

## 第 13 页：人工复杂性

- 理解复杂：配置、模型、模块、runtime 多层耦合
- 改造复杂：dispatch、bridge、脚本、环境都要动
- 验证复杂：不能只跑 train
- 扩展复杂：一个模块成功不代表其他模块自动成立

---

## 第 14 页：为什么需要代码生成

- 适配工作重复性强
- 大量代码属于模式化胶水代码
- 纯人工方式难以规模化复制
- 自动生成更适合统一接口、降低漏改风险

---

## 第 15 页：哪些代码最适合生成

- backend dispatch 骨架
- 模块 shim
- bridge 协议代码
- activation/spec 映射代码
- 测试脚本与 smoke run 脚本

---

## 第 16 页：为什么是大模型

- 模板只会复制，不会理解上下文
- 大模型能读代码、识别 pattern、跨文件生成 patch
- 能补测试、补脚本、补 fallback
- 能结合日志做迭代修复

---

## 第 17 页：大模型在这里的角色

- 代码理解器
- 适配骨架生成器
- bridge 草稿生成器
- 测试/脚本生成器
- 日志驱动修复助手

---

## 第 18 页：模拟方案目标

- 不依赖真实厂商平台也能先验证工作流
- 让大模型参与“分析 -> 生成 -> 执行 -> 修复”
- 先从 `MLP` 做最小闭环
- 后续扩展到 `DIN attention` 等模块

---

## 第 19 页：模拟闭环

- 输入代码仓与适配目标
- 自动分析调用链与替换边界
- 自动生成 patch 与 bridge stub
- 自动运行 smoke test
- 自动解析错误并继续修复

---

## 第 20 页：模拟方案输入

- 当前代码上下文
- 目标模块：`Perceptron`
- 路线选择：`FlagGems / FlagTree`
- 约束条件：trace/script fallback、支持 activation、支持 2D/3D

---

## 第 21 页：模拟方案输出

- backend 分发文件
- route-specific backend 文件
- bridge 文件或 stub
- 对目标模块的 patch
- demo 脚本与测试代码

---

## 第 22 页：平台化路线图

- 第一步：沉淀 `MLP` 样例
- 第二步：扩展 `DIN attention`
- 第三步：自动化验证 train/eval/export/predict
- 第四步：建立适配模板库与知识库

---

## 第 23 页：结论

- 当前 PoC 已证明适配路径可行
- `FlagGems` 与 `FlagTree` 各有定位
- 人工方式适合 PoC，不适合长期规模化
- 下一阶段重点应转向代码生成辅助适配

---

## 第 24 页：结束页

- 当前实验已经不是概念验证，而是可运行 PoC
- 关键收获是“建立统一 backend 边界”
- 关键下一步是“把 PoC 变成自动化能力”
- 目标是从单次 patch 走向可复制的平台化适配

