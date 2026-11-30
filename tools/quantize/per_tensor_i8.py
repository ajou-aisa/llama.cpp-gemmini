#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
# How to run: uv run tools/quantize/per_tensor_i8.py in-f16.gguf out-i8.gguf
"""Per-tensor symmetric INT8: every 2D+ float tensor becomes I8 plus a
`<name>.scale` F32 scalar (absmax / 127), the sidecar the model loader
attaches to I8 weights. 1D tensors (norms) are copied unchanged."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'gguf-py'))
import gguf  # noqa: E402

FLOAT_TYPES = {gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16,
               gguf.GGMLQuantizationType.BF16}


def quantize(values: np.ndarray) -> tuple[np.ndarray, np.float32]:
    absmax = float(np.max(np.abs(values)))
    scale = np.float32(absmax / 127.0 if absmax > 0 else 1.0)
    q = np.clip(np.rint(values / scale), -127, 127).astype(np.int8)
    return q, scale


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()

    reader = gguf.GGUFReader(args.input)
    arch = reader.fields['general.architecture'].contents()
    writer = gguf.GGUFWriter(args.output, arch)
    for field in reader.fields.values():
        if field.name.startswith('GGUF.') or field.name == gguf.Keys.General.ARCHITECTURE:
            continue
        writer.add_key_value(field.name, field.contents(), field.types[0])

    tensors: list[tuple[str, np.ndarray]] = []
    worst = (0.0, '')
    for tensor in reader.tensors:
        data = np.asarray(tensor.data)
        if tensor.tensor_type not in FLOAT_TYPES or data.ndim < 2:
            tensors.append((tensor.name, data))
            continue
        values = data.astype(np.float32)
        q, scale = quantize(values)
        tensors.append((tensor.name, q))
        tensors.append((tensor.name + '.scale', np.array([scale], dtype=np.float32)))
        rel = float(np.linalg.norm(q.astype(np.float32) * scale - values) /
                    max(np.linalg.norm(values), 1e-30))
        worst = max(worst, (rel, tensor.name))
        print(f'{tensor.name:28s} {str(list(data.shape)):14s} scale={scale:.6g} rel_err={rel:.4f}')

    for name, data in tensors:
        writer.add_tensor_info(name, data.shape, data.dtype, data.nbytes)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for _, data in tensors:
        writer.write_tensor_data(data)
    writer.close()
    print(f'wrote {args.output}: {len(tensors)} tensors, worst rel_err {worst[0]:.4f} ({worst[1]})')


if __name__ == '__main__':
    main()
