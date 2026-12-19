from __future__ import annotations

import pytest

from documind.observability.stopwatch import Stopwatch


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


async def test_stages_are_recorded_in_milliseconds_and_repeated_names_add_up() -> None:
    clock = FakeClock()
    watch = Stopwatch(clock)
    async with watch.stage("embed"):
        clock.now += 0.010
    async with watch.stage("rerank"):
        clock.now += 0.2505
    async with watch.stage("embed"):
        clock.now += 0.005
    assert watch.timings_ms == {"embed": pytest.approx(15.0), "rerank": pytest.approx(250.5)}


async def test_a_failing_stage_is_still_recorded() -> None:
    clock = FakeClock()
    watch = Stopwatch(clock)

    async def failing() -> None:
        async with watch.stage("vector"):
            clock.now += 0.003
            raise RuntimeError

    with pytest.raises(RuntimeError):
        await failing()
    assert watch.timings_ms == {"vector": pytest.approx(3.0)}
