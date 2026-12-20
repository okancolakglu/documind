from __future__ import annotations

from evals.tools.calibrate_gate import Scored, choose, sweep


def items() -> list[Scored]:
    return [
        Scored("a1", True, (), 0.51),
        Scored("a2", True, (), 0.90),
        Scored("u1", False, ("off_topic",), 0.15),
        Scored("u2", False, ("topic_exists",), 0.39),
        Scored("u3", False, ("topic_exists",), 0.72),
    ]


def test_sweep_rates() -> None:
    row = {r.threshold: r for r in sweep(items())}[0.40]
    assert row.correct_refusal == round(2 / 3, 4)
    assert row.false_refusal == 0.0
    assert row.off_topic_refusal == 1.0
    assert row.refused == ("u1", "u2")


def test_false_refusals_weigh_double_and_ties_take_the_lower_threshold() -> None:
    rows = sweep(items())
    chosen = choose(rows)
    # 0.40, 0.45 and 0.50 tie (2/3 refused, no answerable lost); 0.55 loses a1 at weight 2.
    assert chosen.threshold == 0.40
    at_055 = next(r for r in rows if r.threshold == 0.55)
    assert at_055.objective == round(2 / 3 - 2 * 0.5, 4)
