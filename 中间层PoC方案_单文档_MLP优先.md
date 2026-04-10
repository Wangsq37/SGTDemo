# TorchEasyRec MLP PoC 方案总览

## 这份文档只做总览，不再混写两套 patch

当前 example 已确认可跑通：

- 仓库：`TorchEasyRec/`
- 入口脚本：`TorchEasyRec/demo.sh`
- 配置：`TorchEasyRec/multi_tower_din_taobao_local.config`
- 目标模块：`TorchEasyRec/tzrec/modules/mlp.py`

这次只验证 `MLP`，不碰：

- `EmbeddingGroup`
- `TorchRec`
- `FBGEMM`
- `DINEncoder` 主体结构
- `multi_tower_din_taobao_local.config`

原因很明确：

- `MLP` 在当前 example 里会命中三处
  - `deep tower MLP`
  - `DIN attention` 里的 `attn_mlp`
  - `final MLP`
- 只改 `tzrec/modules/mlp.py` 就能覆盖当前 example 的核心 dense 路径
- 这一步最适合作为国产芯片接入前的第一层 PoC

## 两套方案必须严格分开

### 方案 A：FlagGems

定位：

- `FlagGems` 是算子适配库路线
- 目标是尽量继续写标准 `PyTorch` 代码
- 通过 `flag_gems` 接管/加速底层算子

适用文档：

- `仅使用FlagGems的算子替换PoC方案_MLP优先.md`

核心特征：

- 业务模块仍然以 `nn.Linear + activation + dropout` 为主
- 在 `MLP` 前向里增加一个很薄的 dispatch
- 有 `FlagGems` 时走 `FlagGems`
- 没有安装时自动 fallback 到 `PyTorch`
- 为了保证 export/predict 稳定，`TorchScript` / `FX trace` 时直接回落到原始 `nn.Sequential`

### 方案 B：FlagTree

定位：

- `FlagTree` 是中间层路线
- 目标不是接管 `PyTorch` 原生 op
- 而是显式插入一个 `MLP operator shim`
- 再让 shim 去调用真正的 `FlagTree bridge`

适用文档：

- `仅使用FlagTree的中间层PoC方案_MLP优先.md`

核心特征：

- `MLP` 前向不直接把“最终目标路径”交给 `torch.nn.Linear`
- 先进入 `tzrec/ops/mlp_backend.py`
- 再进入 `tzrec/ops/_flagtree/flagtree_mlp.py`
- 由 `flagtree_mlp.py` 继续转发到你后续接的 bridge
- 如果 bridge 还没接好，为了保证 `demo.sh` 能完整重跑，文档给出的是“有 warning 的 PyTorch fallback”

## 不要把两套 patch 混着改

建议直接二选一：

1. 想先验证“替换算子库”的路径，就按 `仅使用FlagGems的算子替换PoC方案_MLP优先.md` 改。
2. 想先验证“中间层”的路径，就按 `仅使用FlagTree的中间层PoC方案_MLP优先.md` 改。

不要同时把两套文档里的 `backend.py` / `mlp_backend.py` 混到一起，否则会让 PoC 失去可验证性。

## 当前 example 里 MLP 的真实命中点

`TorchEasyRec/multi_tower_din_taobao_local.config` 中：

- `towers.mlp.hidden_units: [512, 256, 128]`
- `din_towers.attn_mlp.hidden_units: [256, 64]`
- `final.hidden_units: [64]`

对应真实代码命中：

- `TorchEasyRec/tzrec/models/multi_tower_din.py`
- `TorchEasyRec/tzrec/modules/sequence.py`
- `TorchEasyRec/tzrec/modules/mlp.py`

所以这次的判断边界很清楚：

- 你验证的是 dense 路径
- 不是 sparse/embedding 全链路国产化

## 复跑标准

无论你选哪套方案，最后都按同一套标准复跑：

1. `train`
2. `eval`
3. `export`
4. `predict`

对应脚本就是：

```bash
cd /home/azureuser/wsq/SGTDemo/torcheasyrec_demo/TorchEasyRec
bash demo.sh
```

PoC 通过标准：

- `demo.sh` 四步都能走完
- `train/eval/export/predict` 不因为 `MLP` 改造报错
- export 后仍能产出 `scripted_model`
- predict 后仍能产出结果目录

## 最后结论

这次建议按下面顺序推进：

1. 先选一套方案，不要同时上两套。
2. 先只替换 `MLP`。
3. 先把 `demo.sh` 跑通。
4. 确认这一步没问题后，再考虑扩展到 `DIN attention` 或更复杂的 fused op。
