"""v0.7.2 boundary regressions that run without native MLX, vegaml or model weights.

Upstream checks that calibration records follow the caller's option order in
`tests/test_calibrate.py`, which imports torch and is not run whole here. That host case is
mirrored on this package's `records_from_labeled` with a stand-in encoder.
"""

import numpy as np

from laya_mlx.calibrate import records_from_labeled
from laya_mlx.common import QTYPES
from laya_mlx.runtime import RuntimeMixin


class _SlotAgent:
    """Real question checks; slot `s` always scores `s`, so a record shows which option it read."""

    tok = type("Tok", (), {"pad_token_id": 0})()

    def _check_question(self, qid, qdef):
        RuntimeMixin._check_question(qid, qdef)

    def _to_internal(self, qdef):
        return RuntimeMixin._to_internal(qdef)

    def _encode_state(self, state, ids, internal):
        items = []
        for qid in ids:
            q = internal[qid]
            k = 2 if q["t"] == "noul" else len(q["crit"])
            items.append({"ids": [4, 5, 6], "markers": list(range(k)), "qtype": QTYPES[q["t"]]})
        return items

    def _forward(self, batch):
        n, kmax = batch["marker_pos"].shape
        logits = np.tile(np.arange(kmax, dtype=np.float32), (n, 1))
        return logits, np.zeros((n, 2), dtype=np.float32)


def test_calibration_records_follow_the_callers_option_order():
    questions = {
        "c": {
            "type": "choice",
            "instructions": "pick",
            "criteria": ["a", "b", "c"],
            "option_order": [2, 0, 1],
        },
        "s": {
            "type": "score",
            "instructions": "rate",
            "criteria": ["lo", "mid", "hi"],
            "option_order": [1, 2, 0],
        },
        "n": {"type": "noul", "instructions": "yes?", "option_order": [1, 0]},
    }
    targets = {"c": [0.0, 1.0, 0.0], "s": [1.0, 0.0, 0.0], "n": [1.0, 0.0]}
    ordered = records_from_labeled(_SlotAgent(), [("hello", questions, targets)])

    assert ordered[0][1].tolist() == [1.0, 2.0, 0.0]
    assert ordered[1][1].tolist() == [2.0, 0.0, 1.0]
    assert ordered[2][1].tolist() == [1.0, 0.0]
    assert [r[2].tolist() for r in ordered] == [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0]]


def test_calibration_records_without_an_order_are_unchanged():
    questions = {"c": {"type": "choice", "instructions": "pick", "criteria": ["a", "b", "c"]}}
    records = records_from_labeled(_SlotAgent(), [("hello", questions, {"c": [1.0, 0.0, 0.0]})])
    assert records[0][1].tolist() == [0.0, 1.0, 2.0]
