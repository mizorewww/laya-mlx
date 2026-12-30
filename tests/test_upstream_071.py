"""v0.7.1 boundary regressions that run without native MLX, vegaml or model weights.

Upstream checks unreachable temperature buckets in `tests/test_audit_regressions.py` (which
imports torch) and `tests/test_calibration_persistence.py` (which builds a Torch checkpoint), and
case-insensitive fitted labels in suites that build a `FittedQuestion` from vegaml's head matrices.
Those host cases are mirrored here on this package's checkpoint reader and the shipped index.
"""

import copy
import warnings
from types import SimpleNamespace

import pytest

from laya_mlx import common
from laya_mlx import fitted as lf
from laya_mlx.calibrate import apply_calibration_payload


def _runtime_warnings(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn(*args, **kwargs)
    return result, [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]


# ----------------------------------------------------------------- temperature bucket names
def test_the_reachable_vocabulary_is_every_temp_bucket_name():
    reachable = {
        common.temp_bucket(qtype, k)
        for qtype in common.QTYPES.values()
        for k in (1, 2, 3, 5, 6, 10, 11, 20)
    }
    assert len(reachable) == 12
    assert reachable == common.TEMP_BUCKETS
    assert common.unreachable_temperature_buckets({"choise:3-5": 1, "": 2, "noul:2": 3}) == [
        "",
        "choise:3-5",
    ]
    assert common.unreachable_temperature_buckets(None) == []


def test_a_language_override_naming_an_unreachable_bucket_is_reported_and_kept():
    typo = {"en": {"temperature_by_options": {"choise:3-5": 2.5, "choice:3-5": 1.75}}}
    with pytest.warns(RuntimeWarning, match="choise:3-5"):
        resolved = common.resolve_lang_temperatures(typo, [1.0, 1.0, 1.0])
    assert resolved["en"]["temperature_by_options"] == {"choise:3-5": 2.5, "choice:3-5": 1.75}

    _, messages = _runtime_warnings(
        common.resolve_lang_temperatures,
        {"en": {"temperature_by_options": {"choice:3-5": 1.75}}},
        [1.0, 1.0, 1.0],
    )
    assert messages == []


def test_a_calibration_payload_naming_an_unreachable_bucket_is_reported():
    payload = {
        "temperature": [1.0, 1.0, 1.0],
        "temperature_by_options": {"score:3_5": 2.0, "score:3-5": 1.5},
    }
    with pytest.warns(RuntimeWarning, match="score:3_5"):
        apply_calibration_payload(
            SimpleNamespace(model_id_or_path=None, subfolder=None, cfg=None), payload
        )


def test_a_checkpoint_naming_an_unreachable_bucket_is_reported_at_load():
    # `Agent.__init__` reads its temperatures through `read_temperatures`, as upstream's load does.
    cfg = {
        "temperature": [1.0, 1.0, 1.0],
        "temperature_by_options": {"choice:2": 1.5, "choise:3-5": 1.5},
    }
    (temperature, by, raw, raw_by), messages = _runtime_warnings(common.read_temperatures, cfg)
    assert any("this checkpoint" in m and "choise:3-5" in m for m in messages), messages
    assert by["choice:2"] == 1.5 and raw_by["choise:3-5"] == 1.5
    assert temperature == [1.0, 1.0, 1.0] and raw == [1.0, 1.0, 1.0]

    _, messages = _runtime_warnings(
        common.read_temperatures, {"temperature_by_options": {"choice:2": 1.5}}
    )
    assert messages == []


# ----------------------------------------------------------------- fitted option labels
def _choice_head():
    for name in lf.names():
        heads = lf._index()["policies"][name]["heads"]
        for qid, question in lf.questions(name).items():
            if question.get("type") == "choice" and qid in heads:
                return name, qid, question, heads[qid]
    pytest.skip("this build ships no fitted choice head")


def test_a_restyled_choice_still_matches_its_shipped_head():
    name, qid, original, _ = _choice_head()
    restyled = copy.deepcopy(original)
    restyled["criteria"] = {"  %s  " % k.upper(): v for k, v in original["criteria"].items()}
    assert lf.fingerprint(restyled) == lf.fingerprint(original)
    assert lf.match({qid: restyled}) == {qid: {"policy": name, "question": qid}}


def test_label_lookup_ignores_case_and_spacing_and_names_a_missing_label():
    _, _, _, head = _choice_head()
    labels = head["labels"]
    for i, label in enumerate(labels):
        assert lf._label_index(labels, label) == i
        assert lf._label_index(labels, "  %s " % label.upper()) == i
    with pytest.raises(ValueError, match="is not one of"):
        lf._label_index(labels, "no such option")


def test_fitted_question_stays_refused_for_a_restyled_choice():
    name, qid, original, _ = _choice_head()
    restyled = ["  %s  " % k.upper() for k in original["criteria"]]
    with pytest.raises(ValueError, match="official laya"):
        lf.FittedQuestion(name, qid, restyled)
