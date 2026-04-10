# TorchEasyRec Example Dependency Trace

## Scope

This document traces the example you actually ran locally, not all examples in the repo.

- Workspace root: `/home/azureuser/wsq/SGTDemo/torcheasyrec_demo`
- Repo root: `/home/azureuser/wsq/SGTDemo/torcheasyrec_demo/TorchEasyRec`
- Example command script: `TorchEasyRec/demo.sh`
- Example config: `TorchEasyRec/multi_tower_din_taobao_local.config`
- Runtime mode: single GPU, `torchrun --nproc-per-node=1`
- Special local patch: `TorchEasyRec/tzrec/utils/dist_util.py`

If you later switch to another config under `examples/`, this trace will no longer be exact.

## What The Example Runs

`demo.sh` runs four entry points in order:

1. `torchrun ... -m tzrec.train_eval`
2. `torchrun ... -m tzrec.eval`
3. `torchrun ... -m tzrec.export`
4. `torchrun ... -m tzrec.predict`

All four commands are thin wrappers. The real logic is in `tzrec/main.py`.

## Top-Level Call Graph

### Train / Eval

`demo.sh`
-> `tzrec/train_eval.py`
-> `tzrec.main.train_and_evaluate()`
-> `config_util.load_pipeline_config()`
-> `dist_util.init_process_group()`
-> `_create_features()`
-> `features.feature.create_features()`
-> `dataset.create_dataloader()`
-> `_create_model()`
-> `BaseModel.create_class("multi_tower_din")`
-> `models.multi_tower_din.MultiTowerDIN`
-> `TrainWrapper`
-> `DistributedModelParallel`
-> `_train_and_evaluate()`

### Standalone Eval

`demo.sh`
-> `tzrec/eval.py`
-> `tzrec.main.evaluate()`
-> config / feature / dataloader / model creation paths are reused
-> restore checkpoint
-> `_evaluate()`

### Export

`demo.sh`
-> `tzrec/export.py`
-> `tzrec.main.export()`
-> config load
-> feature creation
-> model creation
-> `ScriptWrapper`
-> `utils.export_util.export_model()`
-> exported files under `experiments/.../export`

### Predict

`demo.sh`
-> `tzrec/predict.py`
-> `tzrec.main.predict()`
-> load exported `pipeline.config`
-> create features
-> create dataloader
-> `torch.jit.load(scripted_model.pt)`
-> threaded forward + write loop

## Config-Driven Dependencies Used By This Example

The active config is `multi_tower_din_taobao_local.config`.

It selects these runtime pieces:

- Dataset type: `ParquetDataset`
- FG mode: `FG_DAG`
- Labels: `clk`
- Model type: `multi_tower_din`
- Feature groups:
  - `deep`
  - `seq`
- Loss:
  - `binary_cross_entropy`
- Metric:
  - `auc`

The config uses these feature types:

- `id_feature`
- `raw_feature`
- `sequence_feature`

That means the code path is tied to:

- `tzrec/features/id_feature.py`
- `tzrec/features/raw_feature.py`
- `tzrec/features/feature.py`
- `tzrec/datasets/data_parser.py`
- `tzrec/modules/embedding.py`
- `tzrec/models/multi_tower_din.py`

## Detailed Runtime Trace

### 1. Entry Scripts

These files only parse CLI args and immediately call `tzrec.main`.

- `TorchEasyRec/tzrec/train_eval.py`
- `TorchEasyRec/tzrec/eval.py`
- `TorchEasyRec/tzrec/export.py`
- `TorchEasyRec/tzrec/predict.py`

If you are replacing model operators, these are usually not where you edit.

### 2. Main Orchestration

`TorchEasyRec/tzrec/main.py` is the real control center.

It is responsible for:

- loading the pipeline config
- initializing distributed state
- creating features
- creating dataloaders
- building the model class from config
- wrapping the model for train / eval / export / predict
- saving and restoring checkpoints
- exporting the scripted model

This is the main file to read first if you want to understand end-to-end flow.

## Data Path Dependencies

### 3. Dataloader Creation

The example config sets `dataset_type: ParquetDataset`, so:

`tzrec.main.train_and_evaluate()`
-> `tzrec.datasets.dataset.create_dataloader()`
-> `tzrec.datasets.parquet_dataset.ParquetDataset`
-> `tzrec.datasets.parquet_dataset.ParquetReader`

Relevant files:

- `TorchEasyRec/tzrec/datasets/dataset.py`
- `TorchEasyRec/tzrec/datasets/parquet_dataset.py`

What they do:

- expand parquet paths
- read parquet row groups with `pyarrow.parquet`
- shard / rebalance rows across workers and ranks
- produce Arrow batches
- hand batches to `DataParser`

If you are replacing a data-side operator, row slicing, batching, or output writer, start here.

### 4. Feature Parsing

Because this example uses `fg_mode: FG_DAG`, the raw parquet columns are not used directly as model tensors.
They are parsed by `pyfg`.

Actual path:

`ParquetDataset`
-> `BaseDataset`
-> `DataParser`
-> `DataParser._init_fg_hander()`
-> `pyfg.FgArrowHandler`
-> parsed sparse / dense / sequence tensors

Relevant files:

- `TorchEasyRec/tzrec/datasets/data_parser.py`
- `TorchEasyRec/tzrec/features/feature.py`
- `TorchEasyRec/tzrec/features/id_feature.py`
- `TorchEasyRec/tzrec/features/raw_feature.py`

What is important here:

- `create_features()` expands one `sequence_feature` config into multiple concrete sub-features such as:
  - `click_50_seq__adgroup_id`
  - `click_50_seq__cate_id`
  - `click_50_seq__brand`
- `IdFeature` and `RawFeature` define how each config item becomes FG json and embedding metadata
- `DataParser` converts Arrow arrays into Torch/TorchRec-compatible tensors

If your operator replacement changes input tensor shapes, sparse layout, sequence layout, or FG behavior, this layer matters.

## Model Path Dependencies

### 5. Model Class Selection

The model class is not hardcoded in `main.py`.
It is chosen from config by:

`_create_model()`
-> `config_util.which_msg(model_config, "model")`
-> `BaseModel.create_class(model_cls_name)`

For this example, `model_cls_name` resolves to `multi_tower_din`, which maps to:

- `TorchEasyRec/tzrec/models/multi_tower_din.py`

### 6. Base Rank Model

`MultiTowerDIN` inherits from `RankModel`, which inherits from `BaseModel`.

Important base layers:

- `TorchEasyRec/tzrec/models/model.py`
- `TorchEasyRec/tzrec/models/rank_model.py`

They provide:

- model registration and instantiation
- loss initialization
- metric initialization and updates
- sparse parameter discovery
- train wrapper and predict wrapper
- `EmbeddingGroup` initialization

If you replace the final task head, loss, metrics, or wrapper behavior, this is where to look.

### 7. Actual MultiTowerDIN Forward

The concrete forward of this example is in:

- `TorchEasyRec/tzrec/models/multi_tower_din.py`

Its logic is:

1. `self.init_input()` from `RankModel`
2. build `EmbeddingGroup`
3. build dense towers with `MLP`
4. build sequence towers with `DINEncoder`
5. concatenate tower outputs
6. optional final `MLP`
7. output through `nn.Linear`
8. convert logits to prediction dict

This file is the best edit point if your replacement changes the high-level model architecture.

## Operator-Level Dependencies In This Example

### 8. Embedding Layer

The heaviest lower-level dependency is:

- `TorchEasyRec/tzrec/modules/embedding.py`

This file builds:

- `torchrec.modules.embedding_modules.EmbeddingBagCollection`
- `torchrec.modules.embedding_modules.EmbeddingCollection`
- managed collision variants when needed

For this example:

- non-sequence sparse features in `deep` use `EmbeddingBagCollection`
- sequence/query features in `seq` use `EmbeddingCollection`
- grouping and regrouping of outputs are handled here

Important implication:

- If you want to replace embedding lookup behavior, this is the repo-level edit point.
- But the actual low-level embedding kernel is mostly inside TorchRec / FBGEMM, not custom code in this repo.

### 9. DIN Attention Operator

The DIN attention logic used by this example is in:

- `TorchEasyRec/tzrec/modules/sequence.py`

Specifically, `DINEncoder` does:

- build attention input as `[query, sequence, query-sequence, query*sequence]`
- feed it through an `MLP`
- project to attention score with `nn.Linear`
- mask by sequence length
- `softmax`
- weighted sum over sequence embeddings

Important implication:

- If by "replace operator" you mean replace the core DIN attention computation, this is the primary file.
- This example's DIN path is pure PyTorch. It does not call `tzrec/ops/*` custom Triton/CUDA kernels here.

### 10. MLP Operator

MLP layers are defined in:

- `TorchEasyRec/tzrec/modules/mlp.py`
- `TorchEasyRec/tzrec/modules/activation.py`

The example uses MLP in three places:

- deep tower MLP
- DIN attention MLP
- final MLP

If you want to replace linear, activation, batch norm, layer norm, or dropout behavior, this is the most direct edit point.

### 11. Loss And Metrics

This example uses:

- `binary_cross_entropy`
- `auc`

Resolved in:

- `TorchEasyRec/tzrec/models/rank_model.py`

This path uses:

- `torch.nn.BCEWithLogitsLoss`
- `torchmetrics.AUROC`

If you replace scoring or target behavior, keep this layer in mind.

## Does This Example Use `tzrec/ops/*` Custom Kernels?

Short answer: not in the main model path you just ran.

What is true:

- `tzrec.main._create_model()` sets a `Kernel` enum on the model
- the repo contains many custom ops under `tzrec/ops/*`
- some other models, especially GR / HSTU related ones, do call those custom ops

What is true for this specific example:

- `MultiTowerDIN`
- `DINEncoder`
- `MLP`

do not directly call `tzrec/ops/*`.

The main runtime dependencies for this example are instead:

- `torch.nn`
- `torchrec`
- `fbgemm`
- `pyfg`
- `pyarrow`

So if your goal is to replace the example's core operator, the likely edit points are:

- `tzrec/models/multi_tower_din.py`
- `tzrec/modules/sequence.py`
- `tzrec/modules/mlp.py`
- `tzrec/modules/embedding.py`

not `tzrec/ops/*`, unless you are intentionally introducing a new custom kernel.

## Export And Predict Dependencies

### 12. Export

Export path:

`tzrec.main.export()`
-> `ScriptWrapper`
-> `tzrec.utils.export_util.export_model()`

Relevant file:

- `TorchEasyRec/tzrec/utils/export_util.py`

If you replace an operator in training code, but export fails later, this file is the first place to check.

Reason:

- export may need graph rewriting
- export may patch unsupported ops
- scripted model compatibility matters here

### 13. Predict

Predict path:

`tzrec.main.predict()`
-> load exported `pipeline.config`
-> create features and dataloader again
-> `torch.jit.load(scripted_model.pt)`
-> scripted model forward
-> writer output

Relevant files:

- `TorchEasyRec/tzrec/main.py`
- `TorchEasyRec/tzrec/datasets/dataset.py`
- `TorchEasyRec/tzrec/datasets/parquet_dataset.py`

Important implication:

- replacing an operator is not enough
- the new operator must also survive TorchScript export and scripted inference

## Distributed And Single-GPU Local Patch

Your local single-GPU run also depends on:

- `TorchEasyRec/tzrec/utils/dist_util.py`

Your patch changes two things:

- single-card process group uses `gloo` instead of `nccl`
- single-card path disables DDP-style data parallel wrapping and manually moves wrapped module to the device

This file is not part of the model operator itself, but it is part of the path that made your local example runnable.

## Minimal "What Should I Edit" Map

If your target is:

- replace model composition:
  - `TorchEasyRec/tzrec/models/multi_tower_din.py`
- replace DIN attention operator:
  - `TorchEasyRec/tzrec/modules/sequence.py`
- replace MLP / activation operator:
  - `TorchEasyRec/tzrec/modules/mlp.py`
  - `TorchEasyRec/tzrec/modules/activation.py`
- replace sparse / embedding-side operator:
  - `TorchEasyRec/tzrec/modules/embedding.py`
  - plus possible external dependency behavior in TorchRec / FBGEMM
- replace feature parsing / FG behavior:
  - `TorchEasyRec/tzrec/datasets/data_parser.py`
  - `TorchEasyRec/tzrec/features/*.py`
- make replacement exportable:
  - `TorchEasyRec/tzrec/utils/export_util.py`

## Practical Recommendation

For this specific example, the safest order is:

1. decide which operator you actually want to replace
2. patch the smallest repo-level file first
3. rerun `train_eval`
4. rerun `export`
5. rerun `predict`

That order matters because some replacements train fine but fail in export or scripted inference.

## Summary

For the local tutorial example you ran, the effective dependency chain is:

`demo.sh`
-> `tzrec.main`
-> config load
-> feature creation
-> `ParquetDataset` + `DataParser` + `pyfg`
-> `MultiTowerDIN`
-> `EmbeddingGroup`
-> `MLP` + `DINEncoder` + `nn.Linear`
-> checkpoint / export / scripted predict

The main repo files you are most likely to modify are:

- `TorchEasyRec/tzrec/models/multi_tower_din.py`
- `TorchEasyRec/tzrec/modules/sequence.py`
- `TorchEasyRec/tzrec/modules/mlp.py`
- `TorchEasyRec/tzrec/modules/embedding.py`
- `TorchEasyRec/tzrec/utils/export_util.py`

If you want, the next step can be a second document that traces only one operator in detail, for example:

- DIN attention only
- embedding lookup only
- export path only
- predict path only
