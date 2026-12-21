"""SentenceTransformerEmbeddingProvider load arguments, with a stubbed module (no download)."""

from __future__ import annotations

import sys
import types
from typing import Any, ClassVar

import pytest

from documind.providers.embeddings.sentence_transformers import (
    SentenceTransformerEmbeddingProvider,
)
from documind.providers.model_loading import cuda_load_kwargs


class StubSentenceTransformer:
    instances: ClassVar[list[StubSentenceTransformer]] = []

    def __init__(self, model_name: str, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.max_seq_length = 8192
        StubSentenceTransformer.instances.append(self)

    def get_embedding_dimension(self) -> int:
        return 4


@pytest.fixture(autouse=True)
def stub_sentence_transformers(monkeypatch: pytest.MonkeyPatch) -> None:
    StubSentenceTransformer.instances.clear()
    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = StubSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    fake_torch = types.ModuleType("torch")
    fake_torch.float16 = "float16"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)


def build(device: str, *, cuda_fp16: bool) -> dict[str, Any]:
    SentenceTransformerEmbeddingProvider(
        "org/model", dim=4, batch_size=2, device=device, cuda_fp16=cuda_fp16
    )
    return StubSentenceTransformer.instances[-1].kwargs


def test_cuda_float16_weights_go_straight_onto_the_gpu() -> None:
    kwargs = build("cuda", cuda_fp16=True)
    assert kwargs["device"] == "cuda"
    assert kwargs["model_kwargs"] == {
        "dtype": "float16",
        "device_map": "cuda",
        "use_kernels": False,
    }


@pytest.mark.parametrize(("device", "fp16"), [("cpu", True), ("cpu", False), ("cuda", False)])
def test_other_devices_keep_the_default_load(device: str, fp16: bool) -> None:
    assert build(device, cuda_fp16=fp16)["model_kwargs"] is None


def test_hub_kernels_are_never_requested() -> None:
    # Hub kernels are unpinned code; with device_map transformers would otherwise fetch them.
    assert cuda_load_kwargs("cuda:1", "f16")["use_kernels"] is False
