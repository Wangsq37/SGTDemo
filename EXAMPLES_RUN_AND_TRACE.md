# TorchEasyRec Examples 运行与执行流程追踪

## 结论先说清楚

`examples/` 里的大多数文件不是“拿来就能本地跑”的 demo，而是“模型配置模板”。

仓库里只有少数 example 默认就是本地文件输入。大多数 example 默认使用的是 `OdpsDataset`，输入路径也是 `odps://...`，所以 clone 下来以后不能直接在本地启动。

例如：

- `examples/multi_tower_din_taobao.config` 默认是 `OdpsDataset`
- `examples/multi_tower_taobao.config` 默认是 `OdpsDataset`
- `examples/dssm_taobao.config` 默认是 `OdpsDataset`
- `examples/tdm_taobao.config` 默认是 `ParquetDataset`

所以如果你的目标是“先把 examples 跑起来”，最现实的做法有两种：

1. 使用文档里的本地教程配置和 parquet 样本数据来跑
2. 基于 `examples/*.config` 自己改成本地可用的 `ParquetDataset` 配置

## 推荐的起跑方式

如果你只是想先把一个 example 跑通，建议优先走排序本地教程，对应文档：

- `docs/source/quick_start/local_tutorial.md`

这个教程使用 parquet 数据，本地更容易起跑。

进入项目根目录：

```bash
cd /home/azureuser/wsq/SGTDemo/torcheasyrec_demo/TorchEasyRec
```

## 训练命令

建议第一轮先用单进程，把流程跑通：

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=1 \
  -m tzrec.train_eval \
  --pipeline_config_path multi_tower_din_taobao_local.config \
  --train_input_path 'data/taobao_data_train/*.parquet' \
  --eval_input_path 'data/taobao_data_eval/*.parquet' \
  --model_dir experiments/multi_tower_din_taobao_local
```

说明：

- 不建议直接用 `python -m tzrec.train_eval`
- 即使单卡，也建议统一使用 `torchrun`
- 第一轮先用 `--nproc-per-node=1`
- 等流程确认没问题后，再扩成多卡

## 评估、导出、预测

训练完成后，常见命令如下。

评估：

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=1 \
  -m tzrec.eval \
  --pipeline_config_path experiments/multi_tower_din_taobao_local/pipeline.config \
  --eval_input_path 'data/taobao_data_eval/*.parquet'
```

导出：

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=1 \
  -m tzrec.export \
  --pipeline_config_path experiments/multi_tower_din_taobao_local/pipeline.config \
  --export_dir experiments/multi_tower_din_taobao_local/export
```

预测：

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=1 \
  -m tzrec.predict \
  --scripted_model_path experiments/multi_tower_din_taobao_local/export \
  --predict_input_path 'data/taobao_data_eval/*.parquet' \
  --predict_output_path experiments/multi_tower_din_taobao_local/predict_result \
  --reserved_columns user_id,adgroup_id,clk
```

## 如果你要直接用 `examples/*.config`

这种方式可以，但你要先确认这个 config 能不能本地跑。

至少要检查这几项：

- `train_input_path`
- `eval_input_path`
- `model_dir`
- `data_config.dataset_type`

如果还是下面这种形式，就不能直接本地跑：

```text
train_input_path: "odps://{PROJECT}/tables/..."
eval_input_path: "odps://{PROJECT}/tables/..."
dataset_type: OdpsDataset
```

你需要把它改成类似：

```text
train_input_path: "data/xxx/*.parquet"
eval_input_path: "data/xxx_eval/*.parquet"
dataset_type: ParquetDataset
model_dir: "experiments/xxx_local"
```

## 本地最常见的几个坑

### 1. `model_dir` 已存在

如果 `model_dir` 已经有 checkpoint，再次训练需要加：

```bash
--continue_train
```

否则在训练入口里会直接报错。

### 2. 数据文件数太少

`create_dataloader(...)` 会根据 `world_size` 和 `num_workers` 调整读取逻辑。

如果数据文件数比进程数还少，会报错。

所以本地第一次建议：

- `--nproc-per-node=1`
- config 里的 `num_workers` 设小一点，比如 `0`、`1` 或 `2`

### 3. 不要一开始就多卡加多 worker

第一次先排除配置问题、数据问题、特征解析问题。

如果一上来就是：

- 多卡
- 多 worker
- 大 batch

那出错以后你很难快速定位。

## 怎么追溯执行流程

最重要的是先记住：`tzrec/train_eval.py` 只是参数入口，核心逻辑基本都在 `tzrec/main.py`。

### 训练主链路

推荐按下面顺序看源码：

1. `tzrec/train_eval.py`
2. `tzrec/main.py` 里的 `train_and_evaluate(...)`
3. `tzrec/utils/config_util.py` 里的 `load_pipeline_config(...)`
4. `tzrec/main.py` 里的 `_create_features(...)`
5. `tzrec/datasets/dataset.py` 里的 `create_dataloader(...)`
6. `tzrec/datasets/dataset.py` 里的 `BaseDataset.__iter__()` 和 `_build_batch(...)`
7. `tzrec/datasets/data_parser.py` 里的 `parse(...)` 和 `to_batch(...)`
8. `tzrec/main.py` 里的 `_create_model(...)`
9. 具体模型文件，比如 `tzrec/models/multi_tower_din.py`
10. `tzrec/models/model.py` 里的 `TrainWrapper.forward(...)`
11. `tzrec/main.py` 里的 `_train_and_evaluate(...)`
12. `tzrec/utils/dist_util.py` 里的 `create_train_pipeline(...)`

## 这条链路每一步在做什么

### 1. 入口层

`tzrec/train_eval.py` 负责解析命令行参数，然后调用：

```python
train_and_evaluate(...)
```

### 2. 配置加载

`train_and_evaluate(...)` 首先会读取 config，并用命令行参数覆盖配置里的字段。

例如：

- `--train_input_path`
- `--eval_input_path`
- `--model_dir`

都可能覆盖原始 config。

所以排查配置问题时，不要只看原始 `config` 文件，也要看你命令行传了什么。

### 3. 特征构建

入口接着会调用 `_create_features(...)`，把 `feature_configs` 转成框架里的 feature 对象。

这一步决定了：

- 输入字段怎么解析
- FG 怎么做
- 稀疏特征和稠密特征怎么组织

### 4. Dataloader 构建

`create_dataloader(...)` 会根据 `data_config.dataset_type` 选择具体 dataset：

- `ParquetDataset`
- `OdpsDataset`
- `CsvDataset`
- 其他类型

然后构造 `DataLoader`。

所以你看到 `dataset_type: OdpsDataset` 时，就应该立刻意识到：这份 config 默认不是为本地 parquet 文件准备的。

### 5. Batch 生成

训练时，每个 batch 的主要路径是：

```text
BaseDataset.__iter__()
  -> _build_batch(input_data)
  -> DataParser.parse(input_data)
  -> DataParser.to_batch(output_data)
```

这里面分别负责：

- reader 读原始数据
- sampler 做负采样或额外样本拼接
- DataParser 把原始列转成张量
- 最后包装成框架内部的 `Batch`

如果你要看“我的 parquet 某一列是怎么变成模型输入的”，核心就是看这几层。

### 6. 模型构建

`_create_model(...)` 会根据 `model_config` 里实际设置的 oneof 字段，动态找到具体模型类。

例如 config 里如果写的是：

```text
model_config {
    multi_tower_din {
        ...
    }
}
```

最终会落到：

- `tzrec/models/multi_tower_din.py`

### 7. 前向和 loss

训练时，模型会先包上一层 `TrainWrapper`。

真正的训练前向核心是：

```python
predictions = self.model.predict(batch)
losses = self.model.loss(predictions, batch)
```

也就是说：

- 具体模型文件里重点看 `predict(...)`
- 排序模型公共 loss 逻辑重点看 `RankModel`

### 8. 训练循环

最终训练循环在 `_train_and_evaluate(...)`。

每步最关键的一句是：

```python
losses, predictions, batch = pipeline.progress(train_iterator)
```

这句背后会触发：

- 取下一个 batch
- forward
- backward
- optimizer step
- sparse dist / dense dist 的流水化处理

这个 pipeline 由 `tzrec/utils/dist_util.py` 里的 `create_train_pipeline(...)` 创建。

## 如果你追 `multi_tower_din`，建议这样看

如果你就是想从一个具体 example 入手，我建议拿 `multi_tower_din` 当样本。

建议阅读顺序：

1. `examples/multi_tower_din_taobao.config`
2. `tzrec/main.py` 里的 `_create_model(...)`
3. `tzrec/models/multi_tower_din.py`
4. `tzrec/models/rank_model.py`
5. `tzrec/modules/embedding.py`
6. `tzrec/modules/sequence.py`

你会比较快看清楚这几件事：

- feature group 是怎么组织的
- embedding 是怎么拼出来的
- DIN 序列注意力是怎么接进去的
- 最后的 loss 和 metric 是怎么统一处理的

## 最实用的调试建议

如果你想边跑边追源码，建议这样做：

### 第一轮运行参数尽量收缩

- 单卡
- 单进程
- 小 batch
- 小 `num_workers`
- 最好只跑很少 step

### 推荐断点位置

可以优先在这些函数打断点：

- `train_and_evaluate(...)`
- `create_dataloader(...)`
- `BaseDataset._build_batch(...)`
- `DataParser.parse(...)`
- `DataParser.to_batch(...)`
- `_create_model(...)`
- `MultiTowerDIN.predict(...)`
- `TrainWrapper.forward(...)`
- `_train_and_evaluate(...)`

### 看最终生效配置

训练启动后，框架会把最终配置保存到：

```text
{model_dir}/pipeline.config
```

这个文件非常重要。

因为它已经包含了命令行覆盖后的结果。很多时候排查问题，直接看这个文件比看原始 config 更准。

## 一句话建议

如果你的目标是“先跑起来，再看懂源码”，推荐顺序是：

1. 用本地教程的 parquet 数据和 local config 先跑通单卡训练
2. 把 `num_workers`、`batch_size`、`num_steps` 都调小
3. 从 `tzrec/train_eval.py -> tzrec/main.py -> dataset -> data_parser -> model -> train pipeline` 这条链往下追
4. 看具体模型时，优先挑一个例子，比如 `multi_tower_din`

这样效率最高，也最不容易在框架层里迷路。
