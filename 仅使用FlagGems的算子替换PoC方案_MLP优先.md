# TorchEasyRec 仅使用 FlagGems 的算子替换 PoC 方案

## 目标

这份文档只覆盖一种方式：

- 不引入 `FlagTree`
- 只验证 `FlagGems` 这条“算子适配库”路线
- 先只替换 `MLP`
- 保证 `demo.sh` 的 `train / eval / export / predict` 仍然能走通

这里的重点不是“重写 MLP 算法”，而是：

- 让 `Perceptron.forward()` 在 eager 模式下进入一个很薄的 dispatch
- dispatch 再决定走：
  - `PyTorch`
  - `FlagGems`

## 适用边界

这套 patch 只针对当前 example 的 dense 路径：

- `deep tower MLP`
- `DIN attention` 里的 `attn_mlp`
- `final MLP`

不覆盖：

- `EmbeddingGroup`
- `TorchRec`
- `FBGEMM`
- 其他自定义 Triton kernel

## 需要新增/修改的文件

### 新增

- `TorchEasyRec/tzrec/ops/backend.py`
- `TorchEasyRec/tzrec/ops/mlp_backend.py`
- `TorchEasyRec/tzrec/ops/_flaggems/__init__.py`
- `TorchEasyRec/tzrec/ops/_flaggems/flaggems_mlp.py`

### 修改

- `TorchEasyRec/tzrec/modules/mlp.py`
- `TorchEasyRec/tzrec/modules/mlp_test.py`

---

## 1. 新增 `TorchEasyRec/tzrec/ops/backend.py`

```python
from enum import Enum
from functools import lru_cache
import importlib.util
import os
from typing import Optional, Union


class OpBackend(str, Enum):
    AUTO = "auto"
    PYTORCH = "pytorch"
    FLAGGEMS = "flaggems"


_DEFAULT_ENV = "TZREC_OP_BACKEND"
_MLP_ENV = "TZREC_MLP_BACKEND"


def _normalize_backend(name: Union[str, "OpBackend", None]) -> OpBackend:
    if isinstance(name, OpBackend):
        return name
    if name is None:
        return OpBackend.AUTO
    normalized = str(name).strip().lower()
    for backend in OpBackend:
        if normalized == backend.value:
            return backend
    raise ValueError(
        f"Unsupported backend [{name}], expected one of: "
        + ", ".join(x.value for x in OpBackend)
    )


@lru_cache(maxsize=1)
def is_flaggems_available() -> bool:
    return (
        importlib.util.find_spec("flag_gems") is not None
        or importlib.util.find_spec("flaggems") is not None
    )


def get_requested_backend(env_var: str = _DEFAULT_ENV) -> OpBackend:
    return _normalize_backend(os.environ.get(env_var))


def get_mlp_requested_backend() -> OpBackend:
    mlp_backend = os.environ.get(_MLP_ENV)
    if mlp_backend is not None:
        return _normalize_backend(mlp_backend)
    return get_requested_backend()


def resolve_mlp_backend(
    preferred: Optional[Union[str, OpBackend]] = None,
) -> OpBackend:
    requested = _normalize_backend(preferred)
    if requested == OpBackend.AUTO:
        requested = get_mlp_requested_backend()

    if requested == OpBackend.AUTO:
        if is_flaggems_available():
            return OpBackend.FLAGGEMS
        return OpBackend.PYTORCH
    return requested
```

设计说明：

- `TZREC_MLP_BACKEND` 只影响 `MLP`
- `TZREC_OP_BACKEND` 是总开关兜底
- `auto` 模式下，如果环境里检测到 `flag_gems`，优先走 `FlagGems`

---

## 2. 新增 `TorchEasyRec/tzrec/ops/_flaggems/__init__.py`

```python
# Copyright (c) 2026, Alibaba Group;
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
```

这个文件只用于把目录注册成 Python package。

---

## 3. 新增 `TorchEasyRec/tzrec/ops/_flaggems/flaggems_mlp.py`

```python
from contextlib import nullcontext
from functools import lru_cache
import importlib
import warnings

import torch
from torch import nn


def pytorch_perceptron(
    x: torch.Tensor,
    linear: nn.Linear,
    post_modules: nn.Sequential,
) -> torch.Tensor:
    x = linear(x)
    for module in post_modules:
        x = module(x)
    return x


@lru_cache(maxsize=1)
def _load_flaggems_module():
    for module_name in ("flag_gems", "flaggems"):
        try:
            return importlib.import_module(module_name)
        except ImportError:
            continue
    return None


@lru_cache(maxsize=None)
def _warn_once(message: str) -> None:
    warnings.warn(message, RuntimeWarning, stacklevel=3)


def flaggems_perceptron(
    x: torch.Tensor,
    linear: nn.Linear,
    post_modules: nn.Sequential,
) -> torch.Tensor:
    flaggems_module = _load_flaggems_module()
    if flaggems_module is None:
        _warn_once(
            "TZREC_MLP_BACKEND=flaggems but FlagGems is not installed; "
            "falling back to PyTorch for MLP."
        )
        return pytorch_perceptron(x, linear, post_modules)

    use_gems = getattr(flaggems_module, "use_gems", None)
    context = use_gems() if callable(use_gems) else nullcontext()
    with context:
        return pytorch_perceptron(x, linear, post_modules)
```

这里的关键点：

- `FlagGems` 路线并不要求你重写 `MLP`
- 还是继续执行标准 `linear + activation + dropout`
- 只是把执行包进 `FlagGems` 的上下文里
- 如果环境里没装 `FlagGems`，就 warning 一次后退回 `PyTorch`

这能保证：

- 方案可验证
- 现有 `demo.sh` 能继续跑

---

## 4. 新增 `TorchEasyRec/tzrec/ops/mlp_backend.py`

```python
from typing import Optional, Union

import torch
from torch import nn

from tzrec.ops.backend import OpBackend, resolve_mlp_backend


def pytorch_perceptron(
    x: torch.Tensor,
    linear: nn.Linear,
    post_modules: nn.Sequential,
) -> torch.Tensor:
    x = linear(x)
    for module in post_modules:
        x = module(x)
    return x


def perceptron_forward(
    x: torch.Tensor,
    linear: nn.Linear,
    post_modules: nn.Sequential,
    backend: Optional[Union[str, OpBackend]] = None,
) -> torch.Tensor:
    resolved_backend = resolve_mlp_backend(backend)
    if resolved_backend == OpBackend.FLAGGEMS:
        from tzrec.ops._flaggems.flaggems_mlp import (
            flaggems_perceptron,
        )

        return flaggems_perceptron(x, linear, post_modules)
    return pytorch_perceptron(x, linear, post_modules)
```

这个文件是 dispatch 入口。

业务层只依赖它，不直接依赖 `flag_gems`。

---

## 5. 修改 `TorchEasyRec/tzrec/modules/mlp.py`

只改 import 和 `Perceptron.forward()`。

### 5.1 import 区域改成下面这样

```python
from typing import Dict, List, Optional, Union

import torch
from torch import nn
from torch.fx._symbolic_trace import is_fx_tracing

from tzrec.modules.activation import create_activation
from tzrec.modules.utils import Transpose
from tzrec.ops.mlp_backend import perceptron_forward
```

### 5.2 `Perceptron.forward()` 改成下面这样

```python
def forward(self, input: torch.Tensor) -> torch.Tensor:
    """Forward the module."""
    if torch.jit.is_scripting() or is_fx_tracing():
        return self.perceptron(input)
    return perceptron_forward(
        input,
        linear=self.perceptron[0],
        post_modules=self.perceptron[1:],
    )
```

为什么要保留这段判断：

- `demo.sh` 里有 `export`
- export 阶段通常更依赖 `TorchScript` 稳定性
- 第一版 PoC 不追求让 `FlagGems` 路径也完全进入 `TorchScript`
- 所以脚本化/FX tracing 时直接回退原始 `nn.Sequential`
- eager 的 `train/eval` 仍然走新的 backend dispatch

这是为了先保证当前 example 整链路可跑。

---

## 6. 修改 `TorchEasyRec/tzrec/modules/mlp_test.py`

在文件头部增加这些 import：

```python
import copy
import os
import unittest
from unittest import mock
```

把原来的 `import unittest` 保留即可，变成上面这种组合。

然后在 `MLPTest` 里新增下面两个测试：

```python
    def test_resolve_mlp_backend(self) -> None:
        from tzrec.ops.backend import OpBackend, resolve_mlp_backend

        with mock.patch.dict(os.environ, {"TZREC_MLP_BACKEND": "pytorch"}, clear=False):
            self.assertEqual(resolve_mlp_backend(), OpBackend.PYTORCH)

        with mock.patch.dict(os.environ, {"TZREC_MLP_BACKEND": "flaggems"}, clear=False):
            self.assertEqual(resolve_mlp_backend(), OpBackend.FLAGGEMS)

    @parameterized.expand([["pytorch"], ["flaggems"]])
    def test_mlp_backend_forward(self, backend: str) -> None:
        base_mlp = MLP(
            in_features=16,
            hidden_units=[8, 4, 2],
            activation="nn.ReLU",
            dropout_ratio=0.0,
            use_bn=False,
            use_ln=False,
        )
        base_mlp.eval()

        backend_mlp = copy.deepcopy(base_mlp)
        input = torch.randn(4, 16)
        expected = base_mlp(input)

        with mock.patch.dict(
            os.environ,
            {"TZREC_MLP_BACKEND": backend},
            clear=False,
        ):
            actual = backend_mlp(input)

        torch.testing.assert_close(actual, expected)
```

这两个测试的目的：

- 第一，证明环境变量分发正确
- 第二，证明即使切到 `flaggems`，前向语义仍和 `PyTorch` 一致

---

## 7. 复跑方法

### 7.1 基线

```bash
cd /home/azureuser/wsq/SGTDemo/torcheasyrec_demo/TorchEasyRec
export TZREC_MLP_BACKEND=pytorch
bash demo.sh
```

### 7.2 FlagGems 方案

```bash
cd /home/azureuser/wsq/SGTDemo/torcheasyrec_demo/TorchEasyRec
export TZREC_MLP_BACKEND=flaggems
bash demo.sh
```

如果环境里已经装了 `FlagGems`，这一步会进入 `FlagGems` 上下文。

如果没装：

- 会打印一次 warning
- 然后回退到 `PyTorch`
- 这样 `demo.sh` 的完整链路仍然能继续走完

---

## 8. 为什么这套方案符合“FlagGems 是算子库方式”

因为它没有引入显式中间层 bridge。

它做的事是：

1. 业务模块继续组织标准 `PyTorch` 计算图。
2. `FlagGems` 作为算子适配库接管底层执行。
3. 仓库里只增加一个很薄的选择层，避免把 `flag_gems` 直接写进业务模块。

这和 `FlagTree` 路线本质不同。

## 9. 这套方案的结论

如果你当前的目标是：

- 先最小代价验证“把 `MLP` 交给国产芯片适配算子库”是否可行
- 又不想先定义自定义 operator 边界

那就先用这套 `FlagGems` patch。

它的优点是：

- 改动最小
- 风险最低
- 最适合先把 `demo.sh` 复跑通过
