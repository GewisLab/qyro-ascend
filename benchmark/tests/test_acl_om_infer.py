"""CPU-only tests for the static OM ACL runner using a strict fake ACL API."""

from __future__ import annotations

import ctypes
import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parents[1]


def _load_runner(monkeypatch):
    name = "acl_om_infer_under_test"
    spec = importlib.util.spec_from_file_location(name, BENCH / "acl_om_infer.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class FakeACL:
    def __init__(self, inputs, outputs, *, failure=None):
        self.inputs = inputs
        self.outputs = outputs
        self.failure = failure
        self.events = []
        self.mallocs = {}
        self.allocations = {}
        self.buffers = {}
        self.datasets = {}
        self.copies = []
        self._malloc_count = 0
        self._buffer_count = 0
        self._dataset_count = 0
        self.rt = SimpleNamespace(
            set_device=self.set_device,
            reset_device=self.reset_device,
            create_context=self.create_context,
            destroy_context=self.destroy_context,
            set_context=self.set_context,
            malloc=self.malloc,
            free=self.free,
            memcpy=self.memcpy,
        )
        self.mdl = SimpleNamespace(
            load_from_file=self.load_from_file,
            unload=self.unload,
            create_desc=self.create_desc,
            get_desc=self.get_desc,
            destroy_desc=self.destroy_desc,
            get_num_inputs=lambda desc: len(inputs),
            get_num_outputs=lambda desc: len(outputs),
            get_input_size_by_index=lambda desc, index: math.prod(inputs[index][1]) * inputs[index][2].itemsize,
            get_output_size_by_index=lambda desc, index: math.prod(outputs[index][1]) * outputs[index][2].itemsize,
            get_input_name_by_index=lambda desc, index: inputs[index][0],
            get_output_name_by_index=lambda desc, index: outputs[index][0],
            get_input_data_type=lambda desc, index: inputs[index][3],
            get_output_data_type=lambda desc, index: outputs[index][3],
            get_input_dims=lambda desc, index: (
                {"name": inputs[index][0], "dimCount": len(inputs[index][1]), "dims": list(inputs[index][1])},
                0,
            ),
            get_output_dims=lambda desc, index: (
                {"name": outputs[index][0], "dimCount": len(outputs[index][1]), "dims": list(outputs[index][1])},
                0,
            ),
            create_dataset=self.create_dataset,
            destroy_dataset=self.destroy_dataset,
            add_dataset_buffer=self.add_dataset_buffer,
            execute=self.execute,
        )
        self.init = self._init
        self.finalize = self._finalize
        self.create_data_buffer = self._create_data_buffer
        self.destroy_data_buffer = self._destroy_data_buffer

    def _failed(self, stage):
        return self.failure == stage

    def _init(self):
        self.events.append("init")
        return 1 if self._failed("init") else 0

    def _finalize(self):
        self.events.append("finalize")
        return 0

    def set_device(self, device):
        self.events.append(("set_device", device))
        return 1 if self._failed("set_device") else 0

    def reset_device(self, device):
        self.events.append(("reset_device", device))
        return 0

    def create_context(self, device):
        self.events.append(("create_context", device))
        return (0, 1) if self._failed("create_context") else (100, 0)

    def destroy_context(self, context):
        self.events.append(("destroy_context", context))
        return 0

    def set_context(self, context):
        self.events.append(("set_context", context))
        return 1 if self._failed("set_context") else 0

    def load_from_file(self, path):
        self.events.append(("load", path))
        return (1, 1) if self._failed("load") else (42, 0)

    def unload(self, model_id):
        self.events.append(("unload", model_id))
        return 0

    def create_desc(self):
        self.events.append("create_desc")
        return 0 if self._failed("create_desc") else 200

    def get_desc(self, desc, model_id):
        self.events.append(("get_desc", desc, model_id))
        return 1 if self._failed("get_desc") else 0

    def destroy_desc(self, desc):
        self.events.append(("destroy_desc", desc))
        return 0

    def malloc(self, size, policy):
        self._malloc_count += 1
        if self._failed(f"malloc_{self._malloc_count}"):
            return (0, 1)
        allocation = ctypes.create_string_buffer(size)
        ptr = ctypes.addressof(allocation)
        self.allocations[ptr] = allocation
        self.mallocs[ptr] = size
        self.events.append(("malloc", ptr, size, policy))
        return ptr, 0

    def free(self, ptr):
        self.events.append(("free", ptr))
        return 0

    def _create_data_buffer(self, ptr, size):
        assert ptr in self.mallocs, "data buffer must wrap a real malloc allocation"
        assert self.mallocs[ptr] == size
        self._buffer_count += 1
        buffer = 5000 + self._buffer_count
        self.buffers[buffer] = (ptr, size)
        self.events.append(("create_data_buffer", ptr, size, buffer))
        return 0 if self._failed("create_data_buffer") else buffer

    def _destroy_data_buffer(self, buffer):
        assert buffer in self.buffers
        self.events.append(("destroy_data_buffer", buffer))
        return 0

    def create_dataset(self):
        self._dataset_count += 1
        dataset = 7000 + self._dataset_count
        self.datasets[dataset] = []
        self.events.append(("create_dataset", dataset))
        return 0 if self._failed("create_dataset") else dataset

    def destroy_dataset(self, dataset):
        assert dataset in self.datasets
        self.events.append(("destroy_dataset", dataset))
        return 0

    def add_dataset_buffer(self, dataset, buffer):
        # A raw malloc pointer is never a valid aclDataBuffer argument.
        assert buffer in self.buffers, f"expected aclDataBuffer, got raw pointer {buffer}"
        assert dataset in self.datasets
        self.datasets[dataset].append(buffer)
        self.events.append(("add_dataset_buffer", dataset, buffer))
        return (dataset, 1 if self._failed("add_dataset_buffer") else 0)

    def memcpy(self, dst, dst_size, src, src_size, direction):
        self.copies.append((dst, dst_size, src, src_size, direction))
        self.events.append(("memcpy", direction))
        if self._failed("memcpy"):
            return 1
        ctypes.memmove(dst, src, src_size)
        return 0

    def execute(self, model_id, input_dataset, output_dataset):
        self.events.append(("execute", model_id, input_dataset, output_dataset))
        if self._failed("execute"):
            return 1
        for buffer, output_spec in zip(self.datasets[output_dataset], self.outputs):
            ptr, _ = self.buffers[buffer]
            data = np.ascontiguousarray(output_spec[4], dtype=output_spec[2])
            ctypes.memmove(ptr, data.ctypes.data, data.nbytes)
        return 0


def _args(tmp_path, model, inputs, output, *, names=None, batch=2, extra=()):
    args = ["--model", str(model), "--output", str(output), "--batch", str(batch), *extra]
    for path in inputs:
        args.extend(["--input", str(path)])
    if names:
        for name in names:
            args.extend(["--input-name", name])
    return args


def test_single_npy_legacy_cli_wraps_buffers_and_cleans_up(tmp_path, monkeypatch):
    data = np.arange(6, dtype=np.float32).reshape(2, 3)
    expected = data.sum(axis=1, keepdims=True)
    fake = FakeACL(
        [("obs", (2, 3), expected.dtype, 0)],
        [("action", (2, 1), expected.dtype, 0, expected)],
    )
    module = _load_runner(monkeypatch)
    monkeypatch.setattr(module, "acl", fake)
    input_path = tmp_path / "input.npy"
    output_path = tmp_path / "output.npy"
    np.save(input_path, data)

    module.main(
        _args(tmp_path, "model.om", [input_path], output_path, extra=["--obs-dim", "3", "--act-dim", "1"])
    )

    np.testing.assert_array_equal(np.load(output_path), expected)
    assert [copy[-1] for copy in fake.copies] == [1, 2]
    assert [size for _, size in fake.mallocs.items()] == [data.nbytes, expected.nbytes]
    assert len(fake.buffers) == 2
    for buffer, (ptr, _) in fake.buffers.items():
        assert buffer != ptr
    bound = [event[2] for event in fake.events if event[0] == "add_dataset_buffer"]
    assert bound == list(fake.buffers)

    events = fake.events
    assert events[-1] == "finalize"
    assert events[-2] == ("reset_device", 0)
    assert events[-3] == ("destroy_context", 100)
    assert ("unload", 42) in events
    assert len([event for event in events if event[0] == "destroy_dataset"]) == 2
    assert len([event for event in events if event[0] == "destroy_data_buffer"]) == 2
    assert len([event for event in events if event[0] == "free"]) == 2
    assert max(i for i, event in enumerate(events) if event[0] == "destroy_dataset") < min(
        i for i, event in enumerate(events) if event[0] == "destroy_data_buffer"
    )
    assert max(i for i, event in enumerate(events) if event[0] == "destroy_data_buffer") < min(
        i for i, event in enumerate(events) if event[0] == "free"
    )


def test_repeated_npz_inputs_and_multi_output_npz(tmp_path, monkeypatch):
    left = np.array([[3, 4]], dtype=np.int32)
    right = np.array([1.5, -2.0], dtype=np.float16)
    expected_score = np.array([[7.0, 8.0, 9.0]], dtype=np.float32)
    expected_index = np.array([1], dtype=np.int64)
    fake = FakeACL(
        [("left", left.shape, left.dtype, 3), ("right", right.shape, right.dtype, 1)],
        [
            ("score", expected_score.shape, expected_score.dtype, 0, expected_score),
            ("index", expected_index.shape, expected_index.dtype, 9, expected_index),
        ],
    )
    module = _load_runner(monkeypatch)
    monkeypatch.setattr(module, "acl", fake)
    left_path = tmp_path / "left.npz"
    right_path = tmp_path / "right.npz"
    np.savez(left_path, left=left)
    np.savez(right_path, right=right)
    output_path = tmp_path / "outputs.npz"

    # Supply inputs in reverse model order to prove --input-name controls mapping.
    module.main(
        _args(
            tmp_path,
            "multi.om",
            [right_path, left_path],
            output_path,
            names=["right", "left"],
            batch=1,
        )
    )

    with np.load(output_path) as result:
        assert set(result.files) == {"score", "index"}
        np.testing.assert_array_equal(result["score"], expected_score)
        np.testing.assert_array_equal(result["index"], expected_index)
        assert result["score"].dtype == np.float32
        assert result["index"].dtype == np.int64
    assert [copy[-1] for copy in fake.copies] == [1, 1, 2, 2]
    execute = next(event for event in fake.events if event[0] == "execute")
    assert len(fake.datasets[execute[2]]) == 2
    assert len(fake.datasets[execute[3]]) == 2
    assert fake.events[-1] == "finalize"


def test_single_array_npz_without_input_name(tmp_path, monkeypatch):
    data = np.ones((2, 1), dtype=np.float32)
    fake = FakeACL([("obs", data.shape, data.dtype, 0)], [("out", data.shape, data.dtype, 0, data)])
    module = _load_runner(monkeypatch)
    monkeypatch.setattr(module, "acl", fake)
    input_path = tmp_path / "input.npz"
    output_path = tmp_path / "output.npy"
    np.savez(input_path, arbitrary_array_key=data)
    module.main(_args(tmp_path, "model.om", [input_path], output_path))
    np.testing.assert_array_equal(np.load(output_path), data)


@pytest.mark.parametrize(
    ("failure", "expected_cleanup"),
    [
        ("init", []),
        ("set_device", ["finalize"]),
        ("create_context", ["finalize"]),
        ("load", ["finalize"]),
        ("create_desc", ["finalize"]),
        ("get_desc", ["finalize"]),
        ("malloc_2", ["finalize"]),
        ("create_data_buffer", ["finalize"]),
        ("add_dataset_buffer", ["finalize"]),
        ("memcpy", ["finalize"]),
        ("execute", ["finalize"]),
    ],
)
def test_partial_initialization_always_releases_acquired_resources(
    tmp_path, monkeypatch, failure, expected_cleanup
):
    data = np.ones((2, 1), dtype=np.float32)
    fake = FakeACL([("obs", data.shape, data.dtype, 0)], [("out", data.shape, data.dtype, 0, data)], failure=failure)
    module = _load_runner(monkeypatch)
    monkeypatch.setattr(module, "acl", fake)
    input_path = tmp_path / "input.npy"
    np.save(input_path, data)

    with pytest.raises(RuntimeError):
        module.main(_args(tmp_path, "model.om", [input_path], tmp_path / "output.npy"))

    cleanup_names = [event if isinstance(event, str) else event[0] for event in fake.events]
    for name in expected_cleanup:
        assert name in cleanup_names
    if failure == "set_device":
        assert ("reset_device", 0) not in fake.events
        assert ("destroy_context", 100) not in fake.events
    if failure == "create_context":
        assert ("destroy_context", 100) not in fake.events
        assert ("reset_device", 0) in fake.events
    if failure == "load":
        assert ("unload", 42) not in fake.events
        assert ("destroy_context", 100) in fake.events
    if failure not in {"init", "set_device", "create_context", "load", "create_desc", "get_desc"}:
        assert ("unload", 42) in fake.events
        assert ("destroy_context", 100) in fake.events
    if failure in {"malloc_2", "add_dataset_buffer"}:
        assert len([event for event in fake.events if event[0] == "destroy_dataset"]) == 1
        assert len([event for event in fake.events if event[0] == "destroy_data_buffer"]) == 1
        assert len([event for event in fake.events if event[0] == "free"]) == 1
    if failure in {"memcpy", "execute"}:
        assert len([event for event in fake.events if event[0] == "destroy_dataset"]) == 2
        assert len([event for event in fake.events if event[0] == "destroy_data_buffer"]) == 2
        assert len([event for event in fake.events if event[0] == "free"]) == 2


def test_dtype_mismatch_is_rejected_without_conversion(tmp_path, monkeypatch):
    data = np.ones((2, 1), dtype=np.float64)
    fake = FakeACL(
        [("obs", data.shape, np.dtype(np.float32), 0)],
        [("out", data.shape, np.dtype(np.float32), 0, np.ones(data.shape, dtype=np.float32))],
    )
    module = _load_runner(monkeypatch)
    monkeypatch.setattr(module, "acl", fake)
    input_path = tmp_path / "input.npy"
    np.save(input_path, data)
    with pytest.raises(ValueError, match="automatic dtype conversion is not performed"):
        module.main(_args(tmp_path, "model.om", [input_path], tmp_path / "output.npy"))
    assert fake.events[-1] == "finalize"
    assert not fake.mallocs


def test_multi_output_npy_is_rejected_and_resources_are_released(tmp_path, monkeypatch):
    data = np.ones((2, 1), dtype=np.float32)
    fake = FakeACL(
        [("obs", data.shape, data.dtype, 0)],
        [
            ("out0", data.shape, data.dtype, 0, data),
            ("out1", data.shape, data.dtype, 0, data),
        ],
    )
    module = _load_runner(monkeypatch)
    monkeypatch.setattr(module, "acl", fake)
    input_path = tmp_path / "input.npy"
    np.save(input_path, data)
    with pytest.raises(ValueError, match="multi-output.*npz"):
        module.main(_args(tmp_path, "model.om", [input_path], tmp_path / "output.npy"))
    assert fake.events[-1] == "finalize"
