"""Pack one pinned Pipecat Smart Turn v3.2 graph into Watch inference order."""

import ctypes
import hashlib
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
PRODUCT = ROOT / ".build/rust-turn"
SHA256 = "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"


def conv_activation(graph, w):
    """Evaluate all 256 possible conv2 GELU inputs with the reference CPU kernel.

    Tiny differences in erff can otherwise propagate through all four residual
    blocks. Only this fixed lookup table, never ONNX Runtime, ships on Watch.
    """
    source = graph.node[54].output[0]
    ops = graph.node[55:60]
    sub = onnx.helper.make_graph(
        ops,
        "activation",
        [onnx.helper.make_tensor_value_info(source, onnx.TensorProto.FLOAT, [256])],
        [
            onnx.helper.make_tensor_value_info(
                ops[-1].output[0], onnx.TensorProto.FLOAT, [256]
            )
        ],
        [t for t in graph.initializer if t.name in ("val_1", "val_4", "val_6")],
    )
    model = onnx.helper.make_model(
        sub, ir_version=9, opset_imports=[onnx.helper.make_opsetid("", 18)]
    )
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    codes = np.arange(256, dtype=np.float32) - w["conv1d_1_zero_point"]
    return session.run(None, {source: codes * w["conv1d_1_scale"]})[0]


def activation_table(before, after, bias):
    """Map every possible quantized pre-bias input to a post-GELU code.

    Match the original Rust CPU float32 erff and rounding, including per-channel
    FC bias. Share identical maps and keep the table and column index separate.
    """
    scale, zero = before
    out_scale, out_zero = after
    x = (np.arange(256, dtype=np.float32) - zero) * scale
    x = x[None, :] + bias[:, None]
    erff = ctypes.CDLL(None).erff
    erff.argtypes = [ctypes.c_float]
    erff.restype = ctypes.c_float
    arg = x / np.float32(np.sqrt(2.0))
    error = np.fromiter(map(erff, arg.flat), dtype=np.float32, count=x.size).reshape(
        x.shape
    )
    y = x * (np.float32(0.5) * (1 + error))
    codes = np.clip(np.rint(y / out_scale) + out_zero, 0, 255).astype(np.uint8)
    tables, index = np.unique(codes, axis=0, return_inverse=True)
    assert np.array_equal(tables[index.ravel()], codes)
    return tables, index.ravel()


def pack():
    (model,) = (ROOT / ".build/direct/venv/lib").glob(
        "python*/site-packages/pipecat/audio/turn/smart_turn/data/smart-turn-v3.2-cpu.onnx"
    )
    data = model.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(
            "Unexpected Smart Turn graph. Review operations before updating."
        )
    graph = onnx.load_from_string(data).graph
    w = {t.name: onnx.numpy_helper.to_array(t) for t in graph.initializer}
    out = bytearray(b"ST32")

    def write(x, dtype="<f4"):
        out.extend(np.asarray(x, dtype=dtype).tobytes())

    # Static activation ranges, in graph order. Every output uses uint8.
    ranges = []
    for node in graph.node:
        if node.op_type == "QuantizeLinear":
            scale, zero = (w[k] for k in node.input[1:])
            assert zero.dtype == np.uint8 and scale > 0
            ranges.append((scale, zero))
            write([scale.item(), zero.item()])

    def norm(name):
        write(w[name + ".weight"])
        write(w[name + ".bias"])

    def dense(name, bias=None):
        # Stored as [input,output]. For convolution flatten [time,channel].
        weight = w[name + "_quantized"]
        assert weight.dtype == np.int8 and not w[name + "_zero_point"].any()
        if weight.ndim == 3:
            weight = weight.transpose(2, 1, 0)
        elif name.startswith("inner.classifier"):
            weight = weight.T
        write(weight, "i1")
        write(w[name + "_scale"])
        if name.startswith("inner."):
            # Conv and Gemm add integer bias before output quantization.
            write(w[name.removesuffix("weight") + "bias_quantized"])
        else:
            # MatMul adds floating bias after output quantization.
            write(w[bias + ".bias"] if bias else np.zeros(weight.shape[-1]))

    for index in (1, 2):
        dense(f"inner.encoder.conv{index}.weight")
    write(conv_activation(graph, w))
    write(w["inner.encoder.embed_positions.weight"])
    for i, ids in enumerate(
        [
            (25, 17, 32, 75, 79, 88),
            (100, 92, 107, 148, 152, 161),
            (173, 165, 180, 221, 225, 234),
            (246, 238, 253, 294, 298, 307),
        ]
    ):
        layer = f"inner.encoder.layers.{i}."
        norm(layer + "self_attn_layer_norm")
        norm(layer + "final_layer_norm")
        for idx, bias in zip(
            ids,
            [
                None,
                "self_attn.q_proj",
                "self_attn.v_proj",
                "self_attn.out_proj",
                "fc1",
                "fc2",
            ],
            strict=True,
        ):
            dense(f"val_{idx}", layer + bias if bias else None)
    norm("inner.encoder.layer_norm")
    dense("val_311", "inner.pool_attention.0")
    dense("val_313", "inner.pool_attention.2")
    norm("inner.classifier.1")
    for idx in (0, 4, 6):
        dense(f"inner.classifier.{idx}.weight")
    # The first convolution has no floating bias. FC1 in each block does.
    indices = [(1, np.zeros(1, dtype=np.float32))]
    for i in range(4):
        indices.append((17 + 16 * i, w[f"inner.encoder.layers.{i}.fc1.bias"]))
    for idx, bias in indices:
        tables, cols = activation_table(ranges[idx], ranges[idx + 1], bias)
        print("distinct activation maps", len(tables))
        write([len(tables)], "<u2")
        write(cols, "<u2")
        write(tables, "u1")
    PRODUCT.mkdir(parents=True, exist_ok=True)
    path = PRODUCT / "smart-turn.bin"
    if not path.exists() or path.read_bytes() != out:
        path.write_bytes(out)
    print(f"Packed {len(out):,} bytes from Smart Turn {SHA256[:12]}")


if __name__ == "__main__":
    pack()
