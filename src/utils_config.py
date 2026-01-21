import copy
import os
from typing import Optional, Any, Dict

import numpy as np


def deep_update(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


class _SafeFormatDict(dict):
    def __missing__(self, key):
        return "{" + key + "}"


def _build_format_ctx(cfg: Dict[str, Any]) -> Dict[str, Any]:
    ctx = {}
    paths = cfg.get("paths", {})
    if isinstance(paths, dict):
        ctx.update(paths)
    proj = cfg.get("project", {})
    if isinstance(proj, dict):
        ctx.update({f"project_{k}": v for k, v in proj.items()})
    return ctx


def _resolve_templates(obj: Any, ctx: Dict[str, Any]) -> Any:

    if isinstance(obj, dict):
        return {k: _resolve_templates(v, ctx) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_templates(v, ctx) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_resolve_templates(v, ctx) for v in obj)
    if isinstance(obj, str):
        s = obj
        try:
            s = s.format_map(_SafeFormatDict(ctx))
        except Exception:
            pass
        s = os.path.expandvars(s)
        s = os.path.expanduser(s)
        return s
    return obj


def load_toml(path: str, profile: Optional[str] = None) -> dict:
    # Python >=3.11: tomllib; Python <=3.10: tomli
    try:
        import tomllib  # type: ignore
    except ModuleNotFoundError:
        import tomli as tomllib  # type: ignore

    with open(path, "rb") as f:
        cfg = tomllib.load(f)

    base = {k: v for k, v in cfg.items() if k != "profiles"}
    if profile:
        prof = cfg.get("profiles", {}).get(profile, {})
        base = deep_update(base, prof)
        base["active_profile"] = profile
    else:
        base["active_profile"] = "default"

    ctx = _build_format_ctx(base)
    base = _resolve_templates(base, ctx)

    return base


def save_curve_data(
    path: str,
    y_true: np.ndarray,
    y_score: np.ndarray,
    meta: Optional[dict] = None
):
    obj = {
        "y_true": y_true.astype(np.int8),
        "y_score": y_score.astype(np.float32),
        "meta": {} if meta is None else meta,
    }
    np.savez_compressed(path, **obj)
