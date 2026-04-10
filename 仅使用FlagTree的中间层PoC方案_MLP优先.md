# TorchEasyRec 仅使用 FlagTree 的中间层 PoC 方案

## 目标

这份文档只覆盖一种方式：

- 不引入 `FlagGems`
- 只走 `FlagTree` 中间层路线
- 先只替换 `MLP`
- 保证 `demo.sh` 的 `train / eval / export / predict` 仍然能走通

这里的核心不是“让 `FlagTree` 自动接管 `PyTorch op`”，而是：

- 明确插入一个 `MLP` 的中间层 shim
- 让 `Perceptron.forward()` 先进入 shim
- shim 再决定：
  - 调用真正的 `FlagTree bridge`
  - 或者在 bridge 未接好时回退到 `PyTorch`

这样才符合“中间层”思路。

## 适用边界

这套 patch 只验证当前 example 的 dense 路径：

- `deep tower MLP`
- `DIN attention` 里的 `attn_mlp`
- `final MLP`

不覆盖：

- `EmbeddingGroup`
- `TorchRec`
- `FBGEMM`
- 稀疏路径国产化

## 需要新增/修改的文件

### 新增

- `TorchEasyRec/tzrec/ops/backend.py`
- `TorchEasyRec/tzrec/ops/mlp_backend.py`
- `TorchEasyRec/tzrec/ops/_flagtree/__init__.py`
- `TorchEasyRec/tzrec/ops/_flagtree/flagtree_mlp.py`

### 修改

- `TorchEasyRec/tzrec/modules/mlp.py`
- `TorchEasyRec/tzrec/modules/mlp_test.py`

---

## 1. 新增 `TorchEasyRec/tzrec/ops/backend.py`

```python
from enum import Enum
import os
from typing import Optional, Union


class OpBackend(str, Enum):
    AUTO = "auto"
    PYTORCH = "pytorch"
    FLAGTREE = "flagtree"


_DEFAULT_ENV = "TZREC_OP_BACKEND"
_MLP_ENV = "TZREC_MLP_BACKEND"
_FLAGTREE_ENV = "FLAGTREE_BACKEND"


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


def get_requested_backend(env_var: str = _DEFAULT_ENV) -> OpBackend:
    return _normalize_backend(os.environ.get(env_var))


def get_mlp_requested_backend() -> OpBackend:
    mlp_backend = os.environ.get(_MLP_ENV)
    if mlp_backend is not None:
        return _normalize_backend(mlp_backend)
    return get_requested_backend()


def is_flagtree_configured() -> bool:
    return bool(os.environ.get(_FLAGTREE_ENV))


def resolve_mlp_backend(
    preferred: Optional[Union[str, OpBackend]] = None,
) -> OpBackend:
    requested = _normalize_backend(preferred)
    if requested == OpBackend.AUTO:
        requested = get_mlp_requested_backend()

    if requested == OpBackend.AUTO:
        if is_flagtree_configured():
            return OpBackend.FLAGTREE
        return OpBackend.PYTORCH
    return requested
```

设计说明：

- `TZREC_MLP_BACKEND=flagtree` 是本次 PoC 的显式开关
- `FLAGTREE_BACKEND` 代表你后续真正接入的后端名字
- `auto` 模式下，如果配置了 `FLAGTREE_BACKEND`，优先走 `FlagTree`

---

## 2. 新增 `TorchEasyRec/tzrec/ops/_flagtree/__init__.py`

```python
# Copyright (c) 2026, Alibaba Group;
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
```

这个文件只用于把目录注册成 Python package。

---

## 3. 新增 `TorchEasyRec/tzrec/ops/_flagtree/flagtree_mlp.py`

```python
from functools import lru_cache
import importlib
import os
import warnings

import torch
from torch import nn


_FLAGTREE_IMPL_ENV = "TZREC_FLAGTREE_MLP_IMPL"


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
def _load_flagtree_impl():
    target = os.environ.get(_FLAGTREE_IMPL_ENV, "").strip()
    if not target:
        return None
    if ":" not in target:
        raise ValueError(
            "TZREC_FLAGTREE_MLP_IMPL must be '<python.module>:<callable_name>'."
        )
    module_name, callable_name = target.rsplit(":", 1)
    module = importlib.import_module(module_name)
    fn = getattr(module, callable_name)
    if not callable(fn):
        raise TypeError(f"{target} is not callable.")
    return fn


@lru_cache(maxsize=None)
def _warn_once(message: str) -> None:
    warnings.warn(message, RuntimeWarning, stacklevel=3)


def flagtree_perceptron(
    x: torch.Tensor,
    linear: nn.Linear,
    post_modules: nn.Sequential,
) -> torch.Tensor:
    flagtree_impl = _load_flagtree_impl()
    if flagtree_impl is None:
        _warn_once(
            "TZREC_MLP_BACKEND=flagtree but TZREC_FLAGTREE_MLP_IMPL is not set; "
            "falling back to PyTorch through the FlagTree middleware shim."
        )
        return pytorch_perceptron(x, linear, post_modules)
    return flagtree_impl(x, linear, post_modules)
```

这一层就是中间层 shim。

注意这里的职责边界：

- `tzrec/modules/mlp.py` 不直接认识任何厂商 bridge
- `tzrec/modules/mlp.py` 只调 `mlp_backend.py`
- `mlp_backend.py` 再调 `flagtree_mlp.py`
- `flagtree_mlp.py` 负责找到真正的 bridge

为什么我这里加了 `TZREC_FLAGTREE_MLP_IMPL`：

- `FLAGTREE_BACKEND` 只适合表达“后端名字”
- 但当前仓库里还没有一个真实可 import 的 Python bridge
- 所以 PoC 里要留一个稳定的 Python 侧接入点
- 后面你接厂商 bridge 时，只要让它暴露一个 callable，再把环境变量指过去即可

callable 约定签名就是：

```python
def your_mlp_bridge(
    x: torch.Tensor,
    linear: nn.Linear,
    post_modules: nn.Sequential,
) -> torch.Tensor:
    ...
```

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
    if resolved_backend == OpBackend.FLAGTREE:
        from tzrec.ops._flagtree.flagtree_mlp import (
            flagtree_perceptron,
        )

        return flagtree_perceptron(x, linear, post_modules)
    return pytorch_perceptron(x, linear, post_modules)
```

这个文件是中间层的统一入口。

业务模块只依赖这个入口，不依赖具体 bridge。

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

为什么 `TorchScript` / `FX trace` 时还要直接回原始 `nn.Sequential`：

- 因为 `demo.sh` 里要跑 `export`
- 第一版 PoC 的主要目标是让当前 example 整体走通
- 不是在第一天就让中间层 bridge 完整支持脚本化导出

所以：

- eager 的 `train/eval` 走 `FlagTree shim`
- `export` 阶段则优先保守，直接走原始 `PyTorch` 路径

这样风险最小。

---

## 6. 修改 `TorchEasyRec/tzrec/modules/mlp_test.py`

在文件头部增加这些 import：

```python
import copy
import os
import unittest
from unittest import mock
```

然后在 `MLPTest` 里新增下面两个测试：

```python
    def test_resolve_mlp_backend(self) -> None:
        from tzrec.ops.backend import OpBackend, resolve_mlp_backend

        with mock.patch.dict(os.environ, {"TZREC_MLP_BACKEND": "pytorch"}, clear=False):
            self.assertEqual(resolve_mlp_backend(), OpBackend.PYTORCH)

        with mock.patch.dict(os.environ, {"TZREC_MLP_BACKEND": "flagtree"}, clear=False):
            self.assertEqual(resolve_mlp_backend(), OpBackend.FLAGTREE)

    @parameterized.expand([["pytorch"], ["flagtree"]])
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
- 第二，证明走 `flagtree` shim 后，前向语义仍和原始 `PyTorch` 一致

注意：

- 当前测试只验证 shim 层没有破坏语义
- 还不验证真实厂商 bridge 的数值与性能
- 后者应该在你接入 `TZREC_FLAGTREE_MLP_IMPL` 后单独补专项测试

---

## 7. 复跑方法

### 7.1 基线

```bash
cd /home/azureuser/wsq/SGTDemo/torcheasyrec_demo/TorchEasyRec
export TZREC_MLP_BACKEND=pytorch
bash demo.sh
```

### 7.2 FlagTree 中间层方案

最小可跑形式：

```bash
cd /home/azureuser/wsq/SGTDemo/torcheasyrec_demo/TorchEasyRec
export TZREC_MLP_BACKEND=flagtree
export FLAGTREE_BACKEND=<your_backend_name>
bash demo.sh
```

如果这时还没接入真实 bridge：

- 会打印一次 warning
- 然后由 `flagtree_mlp.py` 回退到 `PyTorch`
- 这样 `demo.sh` 的 `train / eval / export / predict` 仍然能完整跑完

当你接好真实 bridge 后，再补这个环境变量：

```bash
export TZREC_FLAGTREE_MLP_IMPL=your_python_bridge_module:your_mlp_bridge
```

完整形式就是：

```bash
cd /home/azureuser/wsq/SGTDemo/torcheasyrec_demo/TorchEasyRec
export TZREC_MLP_BACKEND=flagtree
export FLAGTREE_BACKEND=<your_backend_name>
export TZREC_FLAGTREE_MLP_IMPL=your_python_bridge_module:your_mlp_bridge
bash demo.sh
```

---

## 8. 为什么这套方案符合“FlagTree 是中间层方式”

因为这里不是让 `FlagTree` 去透明替换 `PyTorch op`。

而是显式建立这条调用链：

`Perceptron.forward()`
-> `tzrec/ops/mlp_backend.py`
-> `tzrec/ops/_flagtree/flagtree_mlp.py`
-> `your bridge`
-> `FlagTree backend`

这才是中间层方案的正确边界。

## 9. 这套方案的结论

如果你当前的目标是：

- 先验证“在 TorchEasyRec 里插一个显式中间层 shim 是否可行”
- 后续再把真正的国产芯片 bridge 往里接

那就先用这套 `FlagTree` patch。

它的优点是：

- 架构边界清楚
- 后续扩展到 `DIN attention`、fused op 更自然
- 不会把业务模块和厂商 bridge 直接绑死
