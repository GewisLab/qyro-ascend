"""Run one static-batch OM model through CANN ACL in an isolated process."""

from __future__ import annotations

import argparse

import acl
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--obs-dim", type=int, default=119)
    parser.add_argument("--act-dim", type=int, default=22)
    args = parser.parse_args()
    data = np.load(args.input).astype(np.float32)
    if data.shape != (args.batch, args.obs_dim):
        raise ValueError(f"unexpected input shape: {data.shape}")
    input_size = data.nbytes
    output_size = args.batch * args.act_dim * 4

    if acl.init() != 0 or acl.rt.set_device(0) != 0:
        raise RuntimeError("ACL initialization failed")
    context, ret = acl.rt.create_context(0)
    if ret != 0 or acl.rt.set_context(context) != 0:
        raise RuntimeError("ACL context creation failed")
    model_id, ret = acl.mdl.load_from_file(args.model)
    if ret != 0:
        raise RuntimeError(f"ACL model load failed: {ret}")
    input_buffer, ret = acl.rt.malloc(input_size, 0)
    output_buffer, ret2 = acl.rt.malloc(output_size, 0)
    if ret != 0 or ret2 != 0:
        raise RuntimeError("ACL buffer allocation failed")
    input_dataset = acl.mdl.create_dataset()
    output_dataset = acl.mdl.create_dataset()
    input_dataset, ret = acl.mdl.add_dataset_buffer(input_dataset, input_buffer)
    output_dataset, ret2 = acl.mdl.add_dataset_buffer(output_dataset, output_buffer)
    if ret != 0 or ret2 != 0:
        raise RuntimeError("ACL dataset buffer binding failed")
    copied = acl.rt.memcpy(input_buffer, input_size, data.ctypes.data, input_size, 2)
    if copied != 0:
        raise RuntimeError(f"ACL H2D copy failed: {copied}")
    executed = acl.mdl.execute(model_id, input_dataset, output_dataset)
    if executed != 0:
        raise RuntimeError(f"ACL execute failed: {executed}")
    output = np.empty((args.batch, args.act_dim), dtype=np.float32)
    copied = acl.rt.memcpy(output.ctypes.data, output_size, output_buffer, output_size, 1)
    if copied != 0:
        raise RuntimeError(f"ACL D2H copy failed: {copied}")
    np.save(args.output, output)


if __name__ == "__main__":
    main()
