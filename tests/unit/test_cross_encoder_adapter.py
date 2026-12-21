"""CrossEncoderReranker with a stubbed ``sentence_transformers`` module (no model download)."""

from __future__ import annotations

import sys
import types
from typing import Any, ClassVar

import anyio
import pytest

from documind.providers.factory import build_reranker
from documind.providers.reranker.cross_encoder import CrossEncoderReranker, model_kwargs
from tests.conftest import make_settings


class StubIdentity:
    """Stands in for ``torch.nn.Identity``: CI installs without the ``ml`` extra."""


class StubCrossEncoder:
    instances: ClassVar[list[StubCrossEncoder]] = []

    def __init__(self, model_name: str, **kwargs: Any) -> None:
        self.model_name = model_name
        self.kwargs = kwargs
        self.predict_kwargs: dict[str, Any] = {}
        self.running = 0
        self.max_running = 0
        StubCrossEncoder.instances.append(self)

    def predict(self, pairs: list[tuple[str, str]], **kwargs: Any) -> list[float]:
        import time

        self.running += 1
        self.max_running = max(self.max_running, self.running)
        time.sleep(0.05)
        self.running -= 1
        self.predict_kwargs = kwargs
        return [float(len(passage)) - 3.0 for _, passage in pairs]


@pytest.fixture(autouse=True)
def stub_sentence_transformers(monkeypatch: pytest.MonkeyPatch) -> None:
    StubCrossEncoder.instances.clear()
    module = types.ModuleType("sentence_transformers")
    module.CrossEncoder = StubCrossEncoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    fake_torch = types.ModuleType("torch")
    fake_torch.nn = types.SimpleNamespace(Identity=StubIdentity)  # type: ignore[attr-defined]
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_torch.float16 = "float16"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)


def test_factory_passes_every_setting_to_the_model() -> None:
    reranker = build_reranker(
        make_settings(
            reranker_provider="cross_encoder",
            reranker_model="org/model",
            reranker_max_length=256,
            reranker_revision="abc123",
            reranker_device="cpu",
        )
    )
    assert isinstance(reranker, CrossEncoderReranker)
    model = StubCrossEncoder.instances[0]
    assert model.model_name == "org/model"
    assert model.kwargs == {
        "device": "cpu",
        "max_length": 256,
        "revision": "abc123",
        "trust_remote_code": False,
        "model_kwargs": {"dtype": "float32"},
    }


async def test_returns_raw_logits_in_input_order() -> None:
    reranker = CrossEncoderReranker("m", max_length=128, batch_size=4, device="cpu", concurrency=1)
    assert await reranker.rerank("q", ["a", "abcd", "ab"]) == [-2.0, 1.0, -1.0]
    assert await reranker.rerank("q", []) == []
    kwargs = StubCrossEncoder.instances[0].predict_kwargs
    assert isinstance(kwargs["activation_fn"], StubIdentity)  # no sigmoid in the adapter
    assert kwargs["batch_size"] == 4


async def test_concurrency_is_bounded_by_the_limiter() -> None:
    reranker = CrossEncoderReranker("m", max_length=128, batch_size=4, device="cpu", concurrency=2)
    async with anyio.create_task_group() as tg:
        for _ in range(6):
            tg.start_soon(reranker.rerank, "q", ["p"])
    assert StubCrossEncoder.instances[0].max_running == 2


@pytest.mark.parametrize(
    ("device", "expected"),
    [("cpu", {"dtype": "f32"}), ("cpu:0", {"dtype": "f32"}), ("cuda", None), ("mps", None)],
)
def test_cpu_always_loads_float32_weights(device: str, expected: object) -> None:
    # gte-multilingual-reranker-base ships float16 weights; on CPU that is several times slower.
    assert model_kwargs(device, "f32") == expected


@pytest.mark.parametrize(
    ("device", "expected"),
    [
        ("cpu", {"dtype": "f32"}),
        ("cuda", {"dtype": "f16", "device_map": "cuda", "use_kernels": False}),
        ("cuda:0", {"dtype": "f16", "device_map": "cuda:0", "use_kernels": False}),
    ],
)
def test_cuda_loads_float16_straight_onto_the_gpu_when_asked(device: str, expected: object) -> None:
    assert model_kwargs(device, "f32", "f16") == expected


def test_adapter_passes_float16_on_cuda() -> None:
    CrossEncoderReranker(
        "org/model", max_length=64, batch_size=2, device="cuda", concurrency=1, cuda_fp16=True
    )
    assert StubCrossEncoder.instances[-1].kwargs["model_kwargs"] == {
        "dtype": "float16",
        "device_map": "cuda",
        "use_kernels": False,
    }


def test_adapter_passes_float32_on_cpu() -> None:
    CrossEncoderReranker("org/model", max_length=64, batch_size=2, device="cpu", concurrency=1)
    assert StubCrossEncoder.instances[-1].kwargs["model_kwargs"] == {"dtype": "float32"}
