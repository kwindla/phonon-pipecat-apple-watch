"""Extract the 16 kHz branch of the project's pinned Silero VAD graph."""

from pathlib import Path
import hashlib
import numpy as np
import onnx

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / ".build/silero"
SHA256 = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"


def pack():
    (model,) = (ROOT / ".build/direct/venv/lib").glob(
        "python*/site-packages/pipecat/audio/vad/data/silero_vad.onnx"
    )
    raw = model.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError(
            "Unexpected Silero graph. Check the 16 kHz branch and tensor ordering."
        )
    graph = onnx.load_from_string(raw).graph
    (branch,) = (
        a.g
        for n in graph.node
        if n.op_type == "If"
        for a in n.attribute
        if a.name == "then_branch"
    )
    tensors = {
        n.output[0].split("Inline_0__")[-1]: onnx.numpy_helper.to_array(
            n.attribute[0].t
        )
        for n in branch.node
        if n.op_type == "Constant"
    }
    output = bytearray()

    def add(name, shape):
        x = tensors[name]
        if x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(name)
        output.extend(x.astype("<f4").tobytes())

    add("stft.forward_basis_buffer", (258, 1, 256))
    for i, (cin, cout) in enumerate([(129, 128), (128, 64), (64, 64), (64, 128)]):
        add(f"encoder.{i}.reparam_conv.weight", (cout, cin, 3))
        add(f"encoder.{i}.reparam_conv.bias", (cout,))
    for side in ("ih", "hh"):
        add("decoder.rnn.weight_" + side, (512, 128))
        add("decoder.rnn.bias_" + side, (512,))
    add("decoder.decoder.2.weight", (1, 128, 1))
    add("decoder.decoder.2.bias", (1,))
    DEST.mkdir(parents=True, exist_ok=True)
    path = DEST / "silero16.bin"
    if not path.exists() or path.read_bytes() != output:
        path.write_bytes(output)
    print(f"Packed {len(output):,} bytes from Silero {SHA256[:12]}")


if __name__ == "__main__":
    pack()
