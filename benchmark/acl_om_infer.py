"""Run static OM models through CANN ACL, including multi-input/output models.

Inputs may be one ``.npy`` file for a single-input model, or repeated
``--input PATH --input-name MODEL_INPUT_NAME`` pairs.  ``.npz`` inputs select
the array named by ``--input-name``; a single-input ``.npz`` may also contain
exactly one array when ``--input-name`` is omitted.  Multi-output models require
an ``.npz`` output path and are saved under their model output names.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

try:
    import acl
except ImportError:  # Keep the module importable for CPU-only test environments.
    acl = None  # type: ignore[assignment]


H2D = 1
D2H = 2

# CANN aclDataType values from acl_base_rt.h.  Types without an unambiguous
# NumPy storage representation (for example BF16) are deliberately rejected.
ACL_DTYPE_TO_NUMPY = {
    0: np.dtype(np.float32),
    1: np.dtype(np.float16),
    2: np.dtype(np.int8),
    3: np.dtype(np.int32),
    4: np.dtype(np.uint8),
    6: np.dtype(np.int16),
    7: np.dtype(np.uint16),
    8: np.dtype(np.uint32),
    9: np.dtype(np.int64),
    10: np.dtype(np.uint64),
    11: np.dtype(np.float64),
    12: np.dtype(np.bool_),
}


@dataclass(frozen=True)
class TensorSpec:
    index: int
    name: str
    shape: tuple[int, ...]
    size: int
    dtype: np.dtype


@dataclass
class _Resources:
    """Own every ACL allocation so partial initialization can be unwound."""

    initialized: bool = False
    device_ready: bool = False
    context: int | None = None
    model_id: int | None = None
    model_desc: int | None = None
    datasets: list[int] = field(default_factory=list)
    data_buffers: list[int] = field(default_factory=list)
    device_ptrs: list[int] = field(default_factory=list)

    def cleanup(self) -> None:
        errors: list[str] = []

        def release(label: str, function: Any, *args: Any) -> None:
            try:
                ret = function(*args)
                if ret != 0:
                    errors.append(f"{label} failed: {ret}")
            except Exception as exc:  # noqa: BLE001 - continue releasing later resources
                errors.append(f"{label} raised: {exc}")

        # Datasets own references to their data buffers, but do not free them.
        for dataset in reversed(self.datasets):
            release("destroy_dataset", acl.mdl.destroy_dataset, dataset)
        self.datasets.clear()
        # A dataBuffer only wraps malloc memory; destroy it before freeing that
        # memory, then unload the model before destroying its context/device.
        for buffer in reversed(self.data_buffers):
            release("destroy_data_buffer", acl.destroy_data_buffer, buffer)
        self.data_buffers.clear()
        for ptr in reversed(self.device_ptrs):
            release("free", acl.rt.free, ptr)
        self.device_ptrs.clear()
        if self.model_id is not None:
            release("unload", acl.mdl.unload, self.model_id)
            self.model_id = None
        if self.model_desc is not None:
            release("destroy_desc", acl.mdl.destroy_desc, self.model_desc)
            self.model_desc = None
        if self.context is not None:
            release("destroy_context", acl.rt.destroy_context, self.context)
            self.context = None
        if self.device_ready:
            release("reset_device", acl.rt.reset_device, 0)
            self.device_ready = False
        if self.initialized:
            release("finalize", acl.finalize)
            self.initialized = False

        if errors:
            message = "; ".join(errors)
            if sys.exc_info()[0] is None:
                raise RuntimeError(f"ACL cleanup failed: {message}")
            print(f"ACL cleanup failed while handling another error: {message}", file=sys.stderr)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--input",
        required=True,
        action="append",
        help="Input .npy/.npz path; repeat for multi-input models",
    )
    parser.add_argument(
        "--input-name",
        action="append",
        help="Model input name (and .npz array key); repeat with --input",
    )
    parser.add_argument("--output", required=True, help="Output .npy or .npz path")
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument(
        "--obs-dim",
        type=int,
        default=None,
        help="Optional legacy shape assertion for a single float32 input",
    )
    parser.add_argument(
        "--act-dim",
        type=int,
        default=None,
        help="Optional legacy shape assertion for a single float32 output",
    )
    args = parser.parse_args(argv)
    if args.batch <= 0:
        parser.error("--batch must be positive")
    if args.obs_dim is not None and args.obs_dim <= 0:
        parser.error("--obs-dim must be positive")
    if args.act_dim is not None and args.act_dim <= 0:
        parser.error("--act-dim must be positive")
    if args.input_name and len(args.input_name) != len(args.input):
        parser.error("--input-name must be repeated exactly once per --input")
    output_suffix = Path(args.output).suffix.lower()
    if output_suffix not in {".npy", ".npz"}:
        parser.error("--output must end in .npy or .npz")
    return args


def _require_success(ret: int, action: str) -> None:
    if ret != 0:
        raise RuntimeError(f"{action} failed: {ret}")


def _decode_name(value: Any, label: str) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"ACL returned an invalid {label} name: {value!r}")
    return value


def _inspect_tensors(model_desc: int, *, output: bool) -> list[TensorSpec]:
    mdl = acl.mdl
    count = mdl.get_num_outputs(model_desc) if output else mdl.get_num_inputs(model_desc)
    if count == 0:
        raise RuntimeError(f"ACL model has no {'outputs' if output else 'inputs'}")

    specs: list[TensorSpec] = []
    for index in range(count):
        label = f"output {index}" if output else f"input {index}"
        size = mdl.get_output_size_by_index(model_desc, index) if output else mdl.get_input_size_by_index(model_desc, index)
        if size == 0:
            raise RuntimeError(f"ACL returned zero size for {label}")
        name = _decode_name(
            mdl.get_output_name_by_index(model_desc, index)
            if output
            else mdl.get_input_name_by_index(model_desc, index),
            label,
        )
        dtype_code = mdl.get_output_data_type(model_desc, index) if output else mdl.get_input_data_type(model_desc, index)
        try:
            dtype = ACL_DTYPE_TO_NUMPY[dtype_code]
        except KeyError as exc:
            raise RuntimeError(f"unsupported ACL dtype {dtype_code} for {label} {name!r}") from exc
        dims, ret = (
            mdl.get_output_dims(model_desc, index)
            if output
            else mdl.get_input_dims(model_desc, index)
        )
        _require_success(ret, f"get dims for {label} {name!r}")
        shape = tuple(int(dim) for dim in dims["dims"][: dims["dimCount"]])
        if not shape or any(dim <= 0 for dim in shape):
            raise RuntimeError(f"non-static or invalid shape {shape} for {label} {name!r}")
        if math.prod(shape) * dtype.itemsize != size:
            raise RuntimeError(
                f"ACL metadata mismatch for {label} {name!r}: "
                f"shape {shape}, dtype {dtype}, size {size}"
            )
        specs.append(TensorSpec(index, name, shape, size, dtype))
    if len({spec.name for spec in specs}) != len(specs):
        raise RuntimeError("ACL model returned duplicate tensor names")
    return specs


def _load_inputs(args: argparse.Namespace, specs: list[TensorSpec]) -> dict[int, np.ndarray]:
    by_name = {spec.name: spec for spec in specs}
    arrays: dict[int, np.ndarray] = {}

    for path, input_name in zip(args.input, args.input_name or [None] * len(args.input)):
        suffix = Path(path).suffix.lower()
        if suffix not in {".npy", ".npz"}:
            raise ValueError(f"unsupported input format {suffix!r} for {path}; use .npy or .npz")
        if suffix == ".npy" and len(specs) != 1:
            raise ValueError("a .npy input is only valid for a single-input OM model")

        if suffix == ".npy":
            value = np.load(path, allow_pickle=False)
            if input_name is None:
                index = specs[0].index
            else:
                spec = by_name.get(input_name)
                if spec is None:
                    raise ValueError(f"unknown model input name {input_name!r}")
                index = spec.index
            if index in arrays:
                raise ValueError(f"duplicate input for model tensor {specs[index].name!r}")
            arrays[index] = value
            continue

        with np.load(path, allow_pickle=False) as archive:
            if input_name is not None:
                spec = by_name.get(input_name)
                if spec is None:
                    raise ValueError(f"unknown model input name {input_name!r}")
                if input_name not in archive.files:
                    raise ValueError(f"{path} does not contain array {input_name!r}")
                index = spec.index
                if index in arrays:
                    raise ValueError(f"duplicate input for model tensor {spec.name!r}")
                arrays[index] = archive[input_name]
            else:
                if len(specs) == 1 and len(archive.files) == 1:
                    index = specs[0].index
                    arrays[index] = archive[archive.files[0]]
                else:
                    raise ValueError(
                        f"{path} needs an unambiguous --input-name; "
                        "provide one --input-name per .npz array"
                    )

    missing = [spec.name for spec in specs if spec.index not in arrays]
    if missing:
        raise ValueError(f"missing model inputs: {missing}")

    for spec in specs:
        value = np.ascontiguousarray(arrays[spec.index])
        if value.dtype != spec.dtype:
            raise ValueError(
                f"input {spec.name!r} has dtype {value.dtype}, expected {spec.dtype}; "
                "automatic dtype conversion is not performed"
            )
        if not value.dtype.isnative:
            raise ValueError(f"input {spec.name!r} must use native byte order")
        if value.shape != spec.shape:
            raise ValueError(f"input {spec.name!r} has shape {value.shape}, expected {spec.shape}")
        if value.nbytes != spec.size:
            raise ValueError(f"input {spec.name!r} has size {value.nbytes}, expected {spec.size}")
        arrays[spec.index] = value

    if args.obs_dim is not None:
        if len(specs) != 1 or specs[0].dtype != np.dtype(np.float32):
            raise ValueError("--obs-dim requires a single float32 model input")
        if arrays[specs[0].index].shape != (args.batch, args.obs_dim):
            raise ValueError("--obs-dim does not match the model input shape")
    return arrays


def _create_buffer(resources: _Resources, size: int) -> tuple[int, int]:
    ptr, ret = acl.rt.malloc(size, 0)
    if ret != 0 or not ptr:
        raise RuntimeError(f"ACL buffer allocation failed: {ret}")
    resources.device_ptrs.append(ptr)
    buffer = acl.create_data_buffer(ptr, size)
    if not buffer:
        raise RuntimeError("acl.create_data_buffer returned a null buffer")
    resources.data_buffers.append(buffer)
    return ptr, buffer


def _create_dataset(resources: _Resources, buffers: list[int]) -> int:
    dataset = acl.mdl.create_dataset()
    if not dataset:
        raise RuntimeError("acl.mdl.create_dataset returned a null dataset")
    resources.datasets.append(dataset)
    for buffer in buffers:
        # add_dataset_buffer expects aclDataBuffer*, not a raw malloc address.
        _, ret = acl.mdl.add_dataset_buffer(dataset, buffer)
        _require_success(ret, "acl.mdl.add_dataset_buffer")
    return dataset


def _save_outputs(path: str, specs: list[TensorSpec], outputs: list[np.ndarray]) -> None:
    suffix = Path(path).suffix.lower()
    if len(specs) > 1 and suffix != ".npz":
        raise ValueError("multi-output OM models require an --output path ending in .npz")
    # Use a file handle so numpy never silently appends another extension.
    with open(path, "wb") as stream:
        if suffix == ".npy":
            np.save(stream, outputs[0], allow_pickle=False)
        else:
            np.savez(stream, **{spec.name: value for spec, value in zip(specs, outputs)})


def run(args: argparse.Namespace) -> None:
    if acl is None:
        raise RuntimeError("pyACL is unavailable; install the CANN Python package")
    if args.input_name and len(args.input_name) != len(args.input):
        raise ValueError("--input-name must be repeated exactly once per --input")

    resources = _Resources()
    try:
        _require_success(acl.init(), "acl.init")
        resources.initialized = True
        _require_success(acl.rt.set_device(0), "acl.rt.set_device")
        resources.device_ready = True
        context, ret = acl.rt.create_context(0)
        _require_success(ret, "acl.rt.create_context")
        if not context:
            raise RuntimeError("acl.rt.create_context returned a null context")
        resources.context = context
        _require_success(acl.rt.set_context(context), "acl.rt.set_context")

        model_id, ret = acl.mdl.load_from_file(args.model)
        _require_success(ret, "acl.mdl.load_from_file")
        resources.model_id = model_id
        model_desc = acl.mdl.create_desc()
        if not model_desc:
            raise RuntimeError("acl.mdl.create_desc returned a null descriptor")
        resources.model_desc = model_desc
        _require_success(acl.mdl.get_desc(model_desc, model_id), "acl.mdl.get_desc")
        input_specs = _inspect_tensors(model_desc, output=False)
        output_specs = _inspect_tensors(model_desc, output=True)
        if len(output_specs) > 1 and Path(args.output).suffix.lower() != ".npz":
            raise ValueError("multi-output OM models require an --output path ending in .npz")
        if args.act_dim is not None:
            if len(output_specs) != 1 or output_specs[0].dtype != np.dtype(np.float32):
                raise ValueError("--act-dim requires a single float32 model output")
            if output_specs[0].shape != (args.batch, args.act_dim):
                raise ValueError("--act-dim does not match the model output shape")

        arrays = _load_inputs(args, input_specs)
        input_buffers: list[tuple[int, int]] = []
        for spec in input_specs:
            input_buffers.append(_create_buffer(resources, spec.size))
        input_dataset = _create_dataset(resources, [buffer for _, buffer in input_buffers])

        output_buffers: list[tuple[int, int]] = []
        for spec in output_specs:
            output_buffers.append(_create_buffer(resources, spec.size))
        output_dataset = _create_dataset(resources, [buffer for _, buffer in output_buffers])

        for spec, (ptr, _) in zip(input_specs, input_buffers):
            data = arrays[spec.index]
            ret = acl.rt.memcpy(ptr, spec.size, data.ctypes.data, spec.size, H2D)
            _require_success(ret, f"H2D copy for input {spec.name!r}")

        _require_success(
            acl.mdl.execute(model_id, input_dataset, output_dataset),
            "acl.mdl.execute",
        )

        outputs: list[np.ndarray] = []
        for spec, (ptr, _) in zip(output_specs, output_buffers):
            output = np.empty(spec.shape, dtype=spec.dtype)
            ret = acl.rt.memcpy(output.ctypes.data, spec.size, ptr, spec.size, D2H)
            _require_success(ret, f"D2H copy for output {spec.name!r}")
            outputs.append(output)
        _save_outputs(args.output, output_specs, outputs)
    finally:
        resources.cleanup()


def main(argv: list[str] | None = None) -> None:
    run(_parse_args(argv))


if __name__ == "__main__":
    main()
