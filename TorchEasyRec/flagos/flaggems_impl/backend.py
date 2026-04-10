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
_FLAGGEMS_VERBOSE_ENV = "TZREC_FLAGGEMS_VERBOSE"
_FLAGGEMS_RECORD_ENV = "TZREC_FLAGGEMS_RECORD"
_FLAGGEMS_RECORD_ONCE_ENV = "TZREC_FLAGGEMS_RECORD_ONCE"
_FLAGGEMS_LOG_PATH_ENV = "TZREC_FLAGGEMS_LOG_PATH"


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


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def is_flaggems_verbose() -> bool:
    return _env_flag(_FLAGGEMS_VERBOSE_ENV, default=True)


def is_flaggems_record_enabled() -> bool:
    return _env_flag(_FLAGGEMS_RECORD_ENV, default=False)


def is_flaggems_record_once() -> bool:
    return _env_flag(_FLAGGEMS_RECORD_ONCE_ENV, default=False)


def get_flaggems_log_path() -> Optional[str]:
    path = os.environ.get(_FLAGGEMS_LOG_PATH_ENV)
    if path is None:
        return None
    path = path.strip()
    return path or None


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
