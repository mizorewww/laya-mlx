"""v0.5.8 boundary regressions that run without native MLX or model weights."""

import logging

import pytest

import laya_mlx
from laya_mlx import serve
from laya_mlx.structured import answers_to_json, questions_from_json_schema


def _warnings(caplog):
    return [r for r in caplog.records if r.name == "laya.serve" and r.levelno == logging.WARNING]


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "10.0.0.5", "laya-host"])
@pytest.mark.parametrize("key", [None, ""])
def test_open_bind_without_a_key_warns(monkeypatch, caplog, host, key):
    if key is None:
        monkeypatch.delenv("LAYA_API_KEY", raising=False)
    else:
        monkeypatch.setenv("LAYA_API_KEY", key)
    with caplog.at_level(logging.WARNING, logger="laya.serve"):
        serve._warn_if_open_bind(host)
    logs = _warnings(caplog)
    assert len(logs) == 1
    assert host in logs[0].getMessage() and "LAYA_API_KEY" in logs[0].getMessage()


@pytest.mark.parametrize("host", ["127.0.0.1", "127.0.0.2", "::1", "localhost", "LOCALHOST"])
def test_loopback_bind_does_not_warn(monkeypatch, caplog, host):
    monkeypatch.delenv("LAYA_API_KEY", raising=False)
    with caplog.at_level(logging.WARNING, logger="laya.serve"):
        serve._warn_if_open_bind(host)
    assert _warnings(caplog) == []


def test_main_warns_before_binding_the_default_host(monkeypatch, caplog):
    uvicorn = pytest.importorskip("uvicorn")
    captured = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: captured.update(kwargs))
    monkeypatch.setattr(serve, "create_app", lambda: None)
    monkeypatch.delenv("LAYA_HOST", raising=False)
    monkeypatch.delenv("LAYA_API_KEY", raising=False)
    with caplog.at_level(logging.WARNING, logger="laya.serve"):
        serve.main()
    assert captured["host"] == "0.0.0.0"
    assert len(_warnings(caplog)) == 1


def test_a_set_key_silences_the_warning_and_is_never_logged(monkeypatch, caplog):
    monkeypatch.setenv("LAYA_API_KEY", "secret-value")
    with caplog.at_level(logging.DEBUG, logger="laya.serve"):
        serve._warn_if_open_bind("0.0.0.0")
    assert _warnings(caplog) == [] and "secret-value" not in caplog.text


def test_boolean_choice_labels_use_their_json_spelling():
    schema = {"type": "object", "properties": {"flag": {"const": True}}}
    assert questions_from_json_schema(schema)["flag"]["criteria"] == {"true": None}
    assert answers_to_json({"flag": {"type": "choice", "choice": "true"}}, schema)["flag"] is True
    assert answers_to_json({"flag": {"type": "choice", "choice": True}}, schema)["flag"] is True


def test_off_option_and_missing_choices_are_omitted():
    schema = {"type": "object", "properties": {"flag": {"const": False}}}
    assert answers_to_json({"flag": {"type": "choice", "choice": "true"}}, schema) == {}
    assert answers_to_json({"flag": {"type": "choice"}}, schema) == {}
    nullable = {"type": "object", "properties": {"x": {"enum": ["a", None]}}}
    assert answers_to_json({"x": {"type": "choice"}}, nullable) == {}
    assert answers_to_json({"x": {"type": "choice", "choice": "null"}}, nullable)["x"] is None
    assert answers_to_json({"x": {"type": "choice", "choice": None}}, nullable)["x"] is None


@pytest.mark.parametrize("name", ["Learner", "Escalator", "vllm_teacher"])
def test_removed_continuous_learning_names_stay_absent(name):
    # Upstream 0.5.7 removes these re-exports of vegaml-learn; this package never shipped them.
    assert name not in laya_mlx.__all__
    with pytest.raises(AttributeError):
        getattr(laya_mlx, name)
