"""v0.5.11 boundary regressions that run without native MLX or model weights."""

import json

import numpy as np
import pytest

from laya_mlx import router_cli
from laya_mlx._eval_policy import load_policy
from laya_mlx.agent import Agent
from laya_mlx.evals import EvalError
from laya_mlx.router import VEGA_MODEL, Router
from laya_mlx.structured import SchemaError, answers_to_json, questions_from_json_schema

Q = {"q": {"type": "choice", "instructions": "Pick", "criteria": ["a", "b"]}}


def _answer(lang=None):
    return {"answers": {"q": {"type": "choice", "choice": "a", "confidence": 0.9}}}


class NoLang:
    def __init__(self):
        self.calls = []

    def system_one(self, state, questions, max_len=None, head_max_len=None):
        self.calls.append("system_one")
        return _answer()

    def predict_batch(self, states, questions, batch_size=16):
        self.calls.append("predict_batch")
        return [_answer() for _ in states]


class HelperRefusesLang:
    # The batched path forwards a language only to an agent with per-language temperatures.
    lang_temperatures = {"fr": 1.0}

    def __init__(self):
        self.calls = []

    def _inner(self):
        raise TypeError("_inner() got an unexpected keyword argument 'lang'")

    def system_one(self, state, questions, lang=None, **kwargs):
        self.calls.append(lang)
        self._inner()

    def predict_batch(self, states, questions, batch_size=16, lang=None, **kwargs):
        self.calls.append(lang)
        self._inner()


def _router(agent):
    router = Router(preload=False)
    router.attach("english", agent)
    return router


def test_lang_is_withheld_from_an_agent_whose_signature_lacks_it():
    agent = NoLang()
    agent.lang_temperatures = {"fr": 1.0}
    router = _router(agent)
    assert router.predict("hello", Q, model="english", lang="fr")["answers"]["q"]["choice"] == "a"
    requests = [{"state": s, "questions": Q, "model": "english", "lang": "fr"} for s in "ab"]
    results = router.predict_batch(requests)
    assert [r["answers"]["q"]["choice"] for r in results] == ["a", "a"]
    assert agent.calls == ["system_one", "predict_batch"]


def test_an_inner_lang_typeerror_is_not_retried_without_the_language():
    agent = HelperRefusesLang()
    router = _router(agent)
    with pytest.raises(TypeError, match="_inner"):
        router.predict("hello", Q, model="english", lang="fr")
    assert agent.calls == ["fr"]
    agent.calls.clear()
    with pytest.raises(TypeError, match="_inner"):
        router.predict_batch([{"state": "hello", "questions": Q, "model": "english", "lang": "fr"}])
    assert agent.calls == ["fr"]


def test_result_processing_failure_reaches_error_and_end_hooks():
    class BadUsage(NoLang):
        def system_one(self, state, questions, **kwargs):
            result = _answer()
            result["usage"] = {"input_tokens": "unknown"}
            return result

    events = []

    class Hooks:
        def on_error(self, ctx):
            events.append(("error", type(ctx.error).__name__))

        def on_predict_end(self, ctx):
            events.append(("end", type(ctx.error).__name__))

    router = _router(BadUsage())
    with pytest.raises(ValueError):
        router.predict("hello", Q, model="english", hooks=[Hooks()])
    assert events == [("error", "ValueError"), ("end", "ValueError")]


def test_explicit_vega_route_reports_the_lane_repo():
    class Lane:
        model_id = "example/vega-reader"

        def predict(self, *args, **kwargs):
            raise AssertionError("routing must not predict")

    for lane, repo in ((Lane(), "example/vega-reader"), ("example/reader", "example/reader")):
        router = Router(preload=False, vega=lane)
        assert router.route("hello", Q, model=VEGA_MODEL)["repo"] == repo
        assert router.route("hello", Q, task=VEGA_MODEL)["repo"] == repo
        assert router.route("hello", Q, model="english")["repo"] == "convaiinnovations/laya"


@pytest.mark.parametrize("flag", ["--image", "--audio", "--video"])
def test_cli_explain_is_refused_beside_media(flag, capsys):
    assert router_cli.main([flag, "sample.bin", "--explain"]) == 2
    assert "--explain" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--image", "--audio", "--video"])
def test_cli_min_confidence_is_accepted_beside_media(flag, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(router_cli, "run", lambda text, args: seen.append(args) or 0)
    assert router_cli.main([flag, "sample.bin", "--min-confidence", "0.5"]) == 0
    assert seen and seen[0].min_confidence == 0.5
    assert "--min-confidence" not in capsys.readouterr().err


def test_escaped_json_pointer_refs_resolve():
    schema = {
        "type": "object",
        "$defs": {"a/b": {"enum": ["x", "y"]}, "c~d": {"enum": ["p", "q"]}},
        "properties": {"s": {"$ref": "#/$defs/a~1b"}, "t": {"$ref": "#/$defs/c~0d"}},
    }
    questions = questions_from_json_schema(schema)
    assert list(questions["s"]["criteria"]) == ["x", "y"]
    assert list(questions["t"]["criteria"]) == ["p", "q"]


def test_duplicate_boolean_enum_is_refused_before_collapsing():
    schema = {"type": "object", "properties": {"f": {"enum": [True, False, True]}}}
    with pytest.raises(SchemaError, match="duplicate"):
        questions_from_json_schema(schema)


def test_non_object_union_branches_are_refused_with_the_path():
    schema = {"type": "object", "properties": {"f": {"anyOf": [{"type": "string"}, "null"]}}}
    with pytest.raises(SchemaError, match="properties.f"):
        questions_from_json_schema(schema)


def test_answers_without_a_value_or_out_of_range_are_omitted():
    schema = {
        "type": "object",
        "properties": {
            "flag": {"type": "boolean"},
            "level": {"type": "integer", "minimum": 1, "maximum": 3},
        },
    }
    assert answers_to_json({"flag": {}, "level": {}}, schema) == {}
    assert answers_to_json({"level": {"score": 99}}, schema) == {}
    assert answers_to_json({"level": {"score": -1}}, schema) == {}
    assert answers_to_json({"flag": {"noul": 0.9}, "level": {"score": 2}}, schema) == {
        "flag": True,
        "level": 3,
    }


def _host_agent(max_len):
    agent = object.__new__(Agent)
    agent.cfg = {"max_len": max_len, "head_max_len": 8}

    class Tok:
        cls_token_id = 2

    agent.tok = Tok()
    agent.shapes = []
    agent._forward = lambda batch: agent.shapes.append(
        (batch["input_ids"].shape, batch["marker_pos"].shape)
    )
    return agent


def test_warmup_never_exceeds_max_len_for_wide_marker_shapes():
    agent = _host_agent(64)
    agent.warmup(shapes=[(1, 64, 64), (2, 8, 3), (1, 512, 1)])
    assert agent.shapes == [((1, 64), (1, 62)), ((2, 8), (2, 3)), ((1, 64), (1, 1))]
    assert all(np.prod(s[0]) > 0 for s in agent.shapes)


def test_calibration_file_with_a_bom_loads(tmp_path):
    agent = object.__new__(Agent)
    seen = []
    import laya_mlx.runtime as runtime

    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"temperature": 1.5}), encoding="utf-8-sig")
    original = runtime.apply_calibration_payload
    runtime.apply_calibration_payload = lambda agent, payload: seen.append(payload)
    try:
        agent.load_calibration(str(path))
    finally:
        runtime.apply_calibration_payload = original
    assert seen == [{"temperature": 1.5}]


def test_eval_messages_quote_paths_without_repr(tmp_path):
    path = tmp_path / "missing" / "policy.json"
    with pytest.raises(EvalError) as error:
        load_policy(str(path))
    assert "invalid gate policy '%s'" % path in str(error.value)
