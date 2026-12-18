"""Configure layout candidate selection and export candidate snapshots.

Edit LAYOUT_VALUES and restart Python to change compiler-wide defaults.
Explicit per-compilation pass_configs override these values. Candidate numbers
are local to a connected component within each PrimFunc and compiler version.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any


LAYOUT_VALUES: dict[str, Any] = {
    # "auto" keeps the existing cost-model selection. "manual" never scores
    # candidates and adopts the requested complete component layout instead.
    "selection": "auto",
    # Used for every component missing from choices in manual mode.
    "default_candidate": 0,
    # Component number -> candidate number, both zero-based. For example
    # {0: 2, 1: 0} selects candidate 2 in component 0 and 0 in component 1.
    "choices": {},
    # Set to a directory, for example "./layout_candidates", to export every
    # generated candidate. Export requests bypass compilation caches.
    "dump_dir": None,
}

LAYOUT_OPTIONS = {f"tl.layout_{name}": name for name in LAYOUT_VALUES}


def _nonnegative_integer(value: Any, name: str) -> int:
    value = getattr(value, "value", value)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")
    return value


def get_layout_options(pass_configs: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Normalize managed layout defaults before lowering and cache lookup."""
    cfg = pass_configs or {}
    values = {name: cfg.get(key, LAYOUT_VALUES[name]) for key, name in LAYOUT_OPTIONS.items()}
    if cfg.get("tl.layout_selection") == "auto" and "tl.layout_choices" not in cfg:
        values["choices"] = {}
    selection = str(values["selection"])
    if selection not in ("auto", "manual"):
        raise ValueError(f"tl.layout_selection must be 'auto' or 'manual', got {selection!r}")
    default = _nonnegative_integer(values["default_candidate"], "tl.layout_default_candidate")
    choices = values["choices"]
    if isinstance(choices, str):
        try:
            choices = json.loads(choices)
        except json.JSONDecodeError as error:
            raise ValueError("tl.layout_choices must map component numbers to candidate numbers") from error
    if choices is None or not hasattr(choices, "items"):
        raise ValueError("tl.layout_choices must map component numbers to candidate numbers")
    normalized_choices = {}
    for component, candidate in choices.items():
        # PassContext maps use String keys. Accept the same canonical spelling
        # in an explicit Python config so repeated normalization is idempotent.
        if isinstance(component, str) and re.fullmatch(r"0|[1-9][0-9]*", component):
            component = int(component)
        component = _nonnegative_integer(component, "tl.layout_choices component")
        key = str(component)
        if key in normalized_choices:
            raise ValueError(f"Duplicate component {component} in tl.layout_choices")
        normalized_choices[key] = _nonnegative_integer(candidate, f"tl.layout_choices[{component}]")
    options: dict[str, Any] = {}
    if selection == "manual":
        options["tl.layout_selection"] = selection
        options["tl.layout_default_candidate"] = default
        options["tl.layout_choices"] = json.dumps(
            dict(sorted(normalized_choices.items(), key=lambda item: int(item[0]))), separators=(",", ":")
        )
    elif normalized_choices:
        raise ValueError("Set tl.layout_selection='manual' to use tl.layout_choices")
    else:
        # Retain an explicit auto setting across repeated normalization when
        # the compiler-wide default is manual.
        if "tl.layout_selection" in cfg:
            options["tl.layout_selection"] = "auto"
        if "tl.layout_default_candidate" in cfg:
            options["tl.layout_default_candidate"] = default
        if "tl.layout_choices" in cfg:
            options["tl.layout_choices"] = "{}"
    dump_dir = values["dump_dir"]
    if dump_dir is not None and str(dump_dir):
        options["tl.layout_dump_dir"] = os.path.abspath(os.path.expanduser(os.fspath(dump_dir)))
    elif "tl.layout_dump_dir" in cfg:
        # Empty String explicitly disables a compiler-wide export directory.
        options["tl.layout_dump_dir"] = ""
    return options


def layout_cache_token(pass_configs: Mapping[str, Any] | None = None) -> str:
    """A hashable token for the JIT factory's in-process shortcut caches."""
    return json.dumps(get_layout_options(pass_configs), sort_keys=True)


def _plain(value):
    if hasattr(value, "items"):
        return {str(key): _plain(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (list, tuple)) or type(value).__name__ == "Array":
        return [_plain(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    scalar = getattr(value, "value", None)
    return scalar if isinstance(scalar, (str, int, float, bool)) else str(value)


def _layout_snapshot(layout):
    from tilelang.layout import Fragment

    def shape(values):
        return [_plain(value) for value in values]

    result = {
        "kind": type(layout).__name__,
        "input_shape": shape(layout.get_input_shape()),
        "output_shape": shape(layout.get_output_shape()),
        "forward_index": [str(expr) for expr in layout.get_forward_index()],
    }
    if isinstance(layout, Fragment):
        result.update(
            replicate=int(layout.replicate_size),
            threads=int(layout.get_thread_size()),
            forward_thread=str(layout.forward_thread),
        )
        if layout.thread_range is not None:
            result["thread_range"] = shape((layout.thread_range.min, layout.thread_range.extent))
        if hasattr(layout, "combine_size"):
            result["combine"] = int(layout.combine_size)
    return result


@lru_cache(maxsize=8)
def _library_digest(path: str, size: int, mtime_ns: int) -> str:
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, suffix=".tmp", delete=False, encoding="utf-8") as output:
            temporary = output.name
            json.dump(value, output, sort_keys=True, indent=2, ensure_ascii=False)
            output.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def _write_layout_trace(func, components, status, failure):
    """Receive native snapshots while their complete solved states are live."""
    import tilelang
    from tilelang import tvm

    config = _plain(tvm.transform.PassContext.current().config)
    if "tl.layout_choices" in config and isinstance(config["tl.layout_choices"], str):
        config["tl.layout_choices"] = json.loads(config["tl.layout_choices"])
    dump_dir = config.get("tl.layout_dump_dir")
    if not dump_dir:
        return
    source = func.script(show_meta=True)
    library = Path(tilelang._LIB_PATH)
    stat = library.stat()
    compiler = {
        "version": tilelang.__version__,
        "native_sha256": _library_digest(str(library), stat.st_size, stat.st_mtime_ns),
    }
    identity = {
        "schema_version": 1,
        "input_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "target": str(func.attrs.get("target", "")),
        "compiler": compiler,
        "pass_configs": {key: value for key, value in config.items() if key != "tl.layout_dump_dir"},
    }
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    name = str(func.attrs.get("global_symbol", "main"))
    safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", name)
    directory = Path(dump_dir) / f"{safe_name}_{fingerprint[:20]}"
    manifest = {
        **identity,
        "fingerprint": fingerprint,
        "kernel": name,
        "selection": config.get("tl.layout_selection", "auto"),
        "cost_model": None if config.get("tl.layout_selection") == "manual" else config.get("tl.layout_cost_model", "register-count"),
        "status": str(status),
        "failure": str(failure) or None,
        "components": [],
    }
    buffer_ids = {}

    def add_buffer(buffer):
        if buffer not in buffer_ids:
            buffer_ids[buffer] = len(buffer_ids)

    for parameter in func.params:
        if parameter in func.buffer_map:
            add_buffer(func.buffer_map[parameter])

    def visit(node):
        if isinstance(node, tvm.tirx.SBlock):
            for buffer in node.alloc_buffers:
                add_buffer(buffer)
            for match in node.match_buffers:
                add_buffer(match.buffer)
        elif isinstance(node, (tvm.tirx.BufferLoad, tvm.tirx.BufferStore)):
            add_buffer(node.buffer)

    tvm.tirx.stmt_functor.post_order_visit(func.body, visit)
    for component in components:
        summary = {
            "id": int(component["id"]),
            "members": _plain(component["members"]),
            "selected_candidate": int(component["selected_candidate"]),
            "candidates": [],
        }
        for candidate in component["candidates"]:
            candidate_id = int(candidate["id"])
            relative = f"component_{summary['id']}/candidate_{candidate_id}.json"
            record = {key: _plain(candidate[key]) for key in ("id", "root", "variant", "status", "failure", "cost") if key in candidate}
            record["selected"] = candidate_id == summary["selected_candidate"]
            summary["candidates"].append({**record, "file": relative})
            buffers = candidate.get("buffers", {})
            for buffer in sorted(buffers, key=lambda buffer: (buffer.name, str(buffer.shape), str(buffer.dtype))):
                add_buffer(buffer)
            record["buffers"] = [
                {
                    "id": buffer_ids[buffer],
                    "name": buffer.name,
                    "dtype": str(buffer.dtype),
                    "scope": buffer.scope(),
                    "shape": [_plain(extent) for extent in buffer.shape],
                    "layout": _layout_snapshot(layout),
                }
                for buffer, layout in sorted(buffers.items(), key=lambda item: buffer_ids[item[0]])
            ]
            record["loops"] = []
            for loop in candidate.get("loops", []):
                snapshot = {str(key): _plain(value) for key, value in loop.items() if key != "layout"}
                if "layout" in loop:
                    snapshot["layout"] = _layout_snapshot(loop["layout"])
                record["loops"].append(snapshot)
            # TVM's native JSON retains bound variables, predicates, thread
            # ranges and buffer identities alongside the readable summaries.
            record["state"] = json.loads(tvm.ir.save_json(candidate))
            _atomic_json(directory / relative, record)
        manifest["components"].append(summary)
    _atomic_json(directory / "input.json", json.loads(tvm.ir.save_json(func)))
    _atomic_json(directory / "manifest.json", manifest)


def _register_layout_trace_callback() -> None:
    import tvm_ffi

    tvm_ffi.register_global_func("tl.layout_inference.write_trace", _write_layout_trace, override=True)


_register_layout_trace_callback()
