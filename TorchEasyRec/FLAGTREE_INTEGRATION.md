# TorchEasyRec FlagTree Integration

## Current contract

`TorchEasyRec/flagos/flagtree_impl` is now split into two layers:

- `flagtree_mlp_backend.py` owns the MLP middleware entry and autograd boundary.
- `flagtree_bridge.py` owns FlagTree runtime detection and custom bridge loading.

The built-in default bridge is intentionally conservative:

- If a real FlagTree bridge is configured, TorchEasyRec uses it.
- If the `flagtree` runtime is installed but no custom bridge is configured, TorchEasyRec uses `FlagTreeTritonBridge`.
- If neither exists, TorchEasyRec falls back to the PyTorch reference bridge.

`FlagTreeTritonBridge` now runs the perceptron linear path with Triton kernels:

- forward linear / add bias
- forward `ReLU` / `SiLU` / `GELU`
- backward `grad_input`
- backward `grad_weight`
- backward `ReLU` / `SiLU` / `GELU`

If you want misconfiguration to fail fast instead of silently falling back, set:

```bash
export TZREC_FLAGTREE_STRICT=1
```

## 1. Install FlagTree

FlagTree's official packaging uses:

- distribution name: `flagtree`
- import module: `triton`

Recommended verification after install:

```bash
python3 -c "from importlib import metadata; import triton; print(metadata.version('flagtree')); print(triton.__file__)"
```

Typical install modes from the official FlagTree repository:

Important: plain upstream `triton` and `FlagTree` both occupy the `triton` Python
module namespace. Do not keep them mixed in the same environment. Prefer a
dedicated conda/venv for FlagTree, or uninstall plain `triton` before installing
`flagtree`.

### Build from source

```bash
export FLAGTREE_BACKEND=<backend_name>
cd /path/to/FlagTree/python
python3 -m pip install . --no-build-isolation -v
```

For `nvidia` / `amd` / `triton-shared`, the upstream README says not to set `FLAGTREE_BACKEND`.

### Install wheel

Install PyTorch first, uninstall plain Triton if needed, then install the backend-specific `flagtree` wheel published by FlagTree.

## 2. Configure TorchEasyRec

At minimum:

```bash
export TZREC_MLP_BACKEND=flagtree
```

Recommended when you have a real bridge module:

```bash
export TZREC_MLP_BACKEND=flagtree
export FLAGTREE_BACKEND=<backend_name>
export TZREC_FLAGTREE_BRIDGE=<python.module>:<bridge_symbol>
export TZREC_FLAGTREE_STRICT=1
```

`TZREC_FLAGTREE_BRIDGE` must point to a class or factory that returns an object implementing:

```python
class FlagTreeBridge:
    def perceptron_forward(self, x_2d, weight, bias, module_specs):
        ...

    def perceptron_backward(
        self,
        grad_output_2d,
        x_2d,
        weight,
        module_specs,
        saved_tensors,
        has_bias,
    ):
        ...
```

The bridge object is responsible for replacing the PyTorch math path with real vendor kernels.

## 3. Run the demo

```bash
cd TorchEasyRec
bash demo_flagtree.sh check
bash demo_flagtree.sh run
```

`demo_flagtree.sh` now defaults to the real Triton bridge instead of fallback:

- `TZREC_MLP_BACKEND=flagtree`
- `TZREC_FLAGTREE_BRIDGE=flagos.flagtree_impl.flagtree_bridge:FlagTreeTritonBridge`
- `TZREC_FLAGTREE_STRICT=1`

Before launch it validates:

- `flagtree` Python package is installed
- `triton` imports successfully from the current env
- the configured bridge symbol can be imported
- CUDA is available
- demo config and parquet inputs exist

For NVIDIA, keep `FLAGTREE_BACKEND` unset unless you are using a custom FlagTree build that explicitly requires it.

Common run pattern:

```bash
conda activate tzrec-flagtree
cd TorchEasyRec
bash demo_flagtree.sh check
CUDA_VISIBLE_DEVICES=0 bash demo_flagtree.sh run
```
