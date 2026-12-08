from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from src.model.transformer_encoder import TransformerBiEncoder


def _make_dummy_input(
    sequence_length: int,
    num_features: int,
    key_vocab_size: int,
    batch_size: int = 2,
    seed: int = 0,
) -> torch.Tensor:
    """Build a dummy input that matches the runtime feature schema.

    Timing features (columns 0..num_features-2) are random in [0, 1] to
    match the post-MinMaxScaler distribution. If key embedding is active
    the last column is a random integer in [0, key_vocab_size - 1] cast
    to float; otherwise it is also in [0, 1].
    """
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand((batch_size, sequence_length, num_features), generator=gen)
    if key_vocab_size > 0:
        key_ids = torch.randint(
            0, key_vocab_size, (batch_size, sequence_length), generator=gen,
        ).float()
        x[..., -1] = key_ids
    return x


def export_model(
    model: TransformerBiEncoder,
    output_path: Path,
    sequence_length: int,
    num_features: int,
) -> None:
    """Export PyTorch model to ONNX format.

    The exporter inspects `model.key_vocab_size` to decide whether the
    last input column is an integer key id (looked up via `nn.Embedding`)
    or a continuous feature. Op-set 18 supports the `Gather` op that the
    embedding lookup compiles to.
    """
    model.eval()
    model.cpu()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    key_vocab_size = getattr(model, "key_vocab_size", 0)
    # Use batch_size=2 in the dummy so the dynamo exporter does not freeze
    # batch as a static 1. The runtime model accepts any batch size.
    dummy_input = _make_dummy_input(
        sequence_length, num_features, key_vocab_size, batch_size=2,
    )
    batch_dim = torch.export.Dim("batch", min=1, max=1024)

    # Use "encoded" rather than "embedding" so the ONNX output name does
    # not collide with the dynamo exporter's internal naming of the
    # `nn.Embedding` lookup that the key-embedding path introduces.
    torch.onnx.export(
        model,
        (dummy_input,),
        str(output_path),
        input_names=["input"],
        output_names=["encoded"],
        dynamic_shapes={"x": {0: batch_dim}},
        opset_version=18,
        dynamo=True,
    )


def run_onnx_inference(
    onnx_path: Path,
    input_array: np.ndarray,
) -> np.ndarray:
    """Run inference on an ONNX model.

    Args:
        onnx_path: path to .onnx file
        input_array: shape [batch_size, sequence_length, num_features], float32

    Returns:
        embeddings: shape [batch_size, embedding_dim], float32
    """
    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )

    result = session.run(
        ["encoded"],
        {"input": input_array.astype(np.float32)},
    )

    return result[0]


def verify_onnx_parity(
    model: TransformerBiEncoder,
    onnx_path: Path,
    sequence_length: int,
    num_features: int,
    batch_size: int = 8,
    atol: float = 1e-5,
    seed: int = 1234,
) -> dict:
    """Compare PyTorch and ONNXRuntime forward passes on the same input.

    Returns a dict with `max_abs_diff`, `mean_abs_diff`, `pt_norms`,
    `ort_norms` (a few sample L2 norms), and `passed` (True iff
    `max_abs_diff <= atol`). The caller is expected to assert on `passed`.
    """
    model.eval()
    model.cpu()
    key_vocab_size = getattr(model, "key_vocab_size", 0)
    x = _make_dummy_input(
        sequence_length, num_features, key_vocab_size,
        batch_size=batch_size, seed=seed,
    )
    with torch.no_grad():
        pt_emb = model(x).cpu().numpy()
    ort_emb = run_onnx_inference(onnx_path, x.numpy())
    diff = np.abs(pt_emb - ort_emb)
    return {
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "pt_norms": np.linalg.norm(pt_emb, axis=1)[:3].tolist(),
        "ort_norms": np.linalg.norm(ort_emb, axis=1)[:3].tolist(),
        "passed": bool(diff.max() <= atol),
    }
