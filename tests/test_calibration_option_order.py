"""Calibration record collection must unpermute logits when `option_order` is set."""

import numpy as np

from laya_mlx.calibrate import (
    fit_abstention_thresholds,
    fit_binning_map,
    records_from_labeled,
)
from laya_mlx.common import temp_bucket
from laya_mlx.runtime import RuntimeMixin


class _WordTok:
    mask_token = "[MASK]"
    mask_token_id = 1
    cls_token_id = 2
    sep_token_id = 3
    pad_token_id = 0

    def __init__(self):
        self._vocab = {"[PAD]": 0, "[MASK]": 1, "[CLS]": 2, "[SEP]": 3}

    def __call__(self, text, add_special_tokens=False, truncation=False, max_length=None):
        ids = []
        for word in str(text).split():
            if word not in self._vocab:
                self._vocab[word] = len(self._vocab)
            ids.append(self._vocab[word])
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids}


class _SlotForwardAgent(RuntimeMixin):
    """Minimal host-only agent whose `_forward` returns slot-ordered logits."""

    def __init__(self, slot_logits):
        self.tok = _WordTok()
        self.cfg = {"max_len": 128, "head_max_len": 64}
        self._slot_logits = [np.asarray(row, dtype=np.float32) for row in slot_logits]

    def _forward(self, batch):
        n = len(self._slot_logits)
        width = max(len(row) for row in self._slot_logits)
        out = np.zeros((n, width), dtype=np.float32)
        for i, row in enumerate(self._slot_logits):
            out[i, : len(row)] = row
        return out, None


def test_records_from_labeled_unpermutes_option_order_for_all_question_types():
    questions = {
        "c": {
            "type": "choice",
            "instructions": "Pick one",
            "criteria": {"alpha": "first", "beta": "second", "gamma": "third"},
            "option_order": [2, 0, 1],
        },
        "s": {
            "type": "score",
            "instructions": "Rate it",
            "criteria": ["low", "mid", "high"],
            "option_order": [1, 2, 0],
        },
        "n": {
            "type": "noul",
            "instructions": "Does it hold?",
            "option_order": [1, 0],
        },
        "plain": {
            "type": "choice",
            "instructions": "Canonical order",
            "criteria": ["x", "y"],
        },
    }
    # Slot s carries option `option_order[s]`:
    #   c: slot 0 -> opt 2 (30), slot 1 -> opt 0 (10), slot 2 -> opt 1 (20) => canonical [10, 20, 30]
    #   s: slot 0 -> opt 1 (20), slot 1 -> opt 2 (30), slot 2 -> opt 0 (10) => canonical [10, 20, 30]
    #   n: slot 0 -> opt 1 (true, 4.0), slot 1 -> opt 0 (false, -4.0)       => canonical [-4.0, 4.0]
    #   plain: canonical [1.5, -0.5]
    agent = _SlotForwardAgent(
        [
            [30.0, 10.0, 20.0],
            [20.0, 30.0, 10.0],
            [4.0, -4.0],
            [1.5, -0.5],
        ]
    )
    targets = {
        "c": [0.0, 0.0, 1.0],
        "s": [0.0, 0.0, 1.0],
        "n": [0.0, 1.0],
        "plain": [1.0, 0.0],
    }

    records = records_from_labeled(agent, [("state", questions, targets)])
    assert len(records) == 4
    np.testing.assert_allclose(records[0][1], [10.0, 20.0, 30.0])
    np.testing.assert_allclose(records[1][1], [10.0, 20.0, 30.0])
    np.testing.assert_allclose(records[2][1], [-4.0, 4.0])
    np.testing.assert_allclose(records[3][1], [1.5, -0.5])


def test_permuted_option_order_calibration_fits_accurate_binning_and_abstention():
    # Option 0 ("a") is in slot 1 (`option_order=[2, 0, 1]`). A model that puts high logit on slot 1
    # predicts option 0 with ~99.5% confidence and 100% accuracy in canonical option order.
    question = {
        "q": {
            "type": "choice",
            "instructions": "Pick one",
            "criteria": ["a", "b", "c"],
            "option_order": [2, 0, 1],
        }
    }
    target = {"q": [1.0, 0.0, 0.0]}
    agent = _SlotForwardAgent([[-1.0, 5.0, -1.0]])
    pairs = [("state", question, target) for _ in range(20)]

    records = records_from_labeled(agent, pairs)
    bucket = temp_bucket(0, 3)
    binning = fit_binning_map(records, [1.0, 1.0, 1.0], {}, bins=5, min_bucket_n=10)
    assert binning[bucket]["values"][-1] == 1.0

    thresholds = fit_abstention_thresholds(
        records,
        [1.0, 1.0, 1.0],
        {},
        target_error=0.05,
        min_bucket_n=10,
        conservative=False,
    )
    assert thresholds[bucket] < 1.0
