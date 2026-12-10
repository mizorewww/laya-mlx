"""v0.6.0 boundary regressions that run without native MLX, vegaml or model weights.

Upstream's `tests/test_fitted.py` imports `laya.vega` and skips without vegaml, so its host
cases (the catalogue, matching, and the Router's routing through an attached agent) are mirrored
here on the shipped index alone.
"""

import copy
import warnings

import pytest

import laya_mlx
from laya_mlx import fitted as lf
from laya_mlx.agent import Agent, wants_vega
from laya_mlx.router import VEGA_MODEL, Router

SENT = ("ai-ops-triage", "model-routing", "tool-calling")
PLAIN = {"q": {"type": "noul", "instructions": "Is this about money?"}}
STATE = "Please refund the duplicate charge on invoice 4411 today."
ENCODERS = ("english", "multilingual")


@pytest.fixture(autouse=True)
def _no_env_default(monkeypatch):
    monkeypatch.delenv("LAYA_VEGA_DEFAULT", raising=False)


class _Attached:
    """An attached vega agent that answers `fitted_routes` from the shipped index, as
    official `VegaAgent.fitted_routes` does on the default reader."""

    model_id = "attached"

    def __init__(self, routes=None):
        self.vega = type("E", (), {"heads": {}})()
        self._routes = routes

    def predict(self, *a, **k):
        raise AssertionError("not reached")

    def fitted_routes(self, questions):
        if self._routes is None:
            return lf.match(questions)
        return {q: hit for q, hit in self._routes.items() if q in questions}


# ----------------------------------------------------------------------------- the catalogue
def test_the_index_ships_and_the_module_is_a_lazy_attribute():
    assert laya_mlx.fitted is lf
    names = lf.names()
    assert set(SENT) <= set(names) and len(names) == 13
    for name in names:
        qs = lf.questions(name)
        assert all(q["type"] in ("noul", "choice", "score") for q in qs.values())
        d = lf.describe(name)
        assert d["reader"] == "Qwen3.5-0.8B" and isinstance(d["router_sends_to_vega"], bool)


def test_the_router_flag_is_the_ten_point_rule():
    for name in lf.names():
        v = lf.describe(name)["versus_encoder"]
        expected = v["vega_correct"] - v["encoder_correct"] >= 0.10 * v["answers"]
        assert lf.sends_to_vega(name) == expected, name
    assert tuple(n for n in lf.names() if lf.sends_to_vega(n)) == SENT


def test_questions_returns_a_copy_and_unknown_names_say_what_ships():
    name = lf.names()[0]
    qs = lf.questions(name)
    qs[next(iter(qs))]["instructions"] = "changed"
    assert lf.questions(name)[next(iter(qs))]["instructions"] != "changed"
    with pytest.raises(KeyError, match="no fitted policy named 'nope'"):
        lf.questions("nope")


def test_match_is_by_content_and_one_changed_word_is_not_matched():
    q = lf.questions("tool-calling")["tool"]
    renamed = copy.deepcopy(q)
    renamed["instructions"] = "  " + q["instructions"].upper() + " "
    renamed["criteria"] = dict(reversed(list(q["criteria"].items())))
    assert lf.match({"mine": renamed}) == {"mine": {"policy": "tool-calling", "question": "tool"}}
    worded = dict(copy.deepcopy(q), instructions=q["instructions"] + " Answer carefully.")
    assert lf.match({"a": worded}) == {}


def test_router_match_is_the_part_of_match_whose_workflow_goes_to_vega():
    for name in lf.names():
        qs = lf.questions(name)
        assert set(lf.router_match(qs)) <= set(lf.match(qs))
        assert bool(lf.router_match(qs)) == (name in SENT), name
    mixed = dict(lf.questions("email-triage"), tool=lf.questions("tool-calling")["tool"])
    assert set(lf.router_match(mixed)) == {"tool"}


def test_the_head_matrices_are_refused_by_name():
    with pytest.raises(ValueError, match="official laya"):
        lf.FittedQuestion("tool-calling", "tool", ["a"])
    with pytest.raises(ValueError, match="official laya"):
        lf.heads_for({"t": lf.questions("tool-calling")["tool"]})
    assert lf.heads_for(PLAIN) == {}


# ----------------------------------------------------------------------------- the Router
def test_an_attached_agent_sends_three_workflows_to_vega():
    r = Router(vega=_Attached())
    assert r.route(STATE, PLAIN).model in ENCODERS
    for name in lf.names():
        d = r.route(STATE, lf.questions(name))
        if name in SENT:
            assert d.model == VEGA_MODEL and "fitted heads" in d.reason, name
        else:
            assert d.model in ENCODERS, name
    assert r.route(STATE, lf.questions("tool-calling"), model="english").model == "english"


def test_an_attached_agent_answers_for_itself():
    sent = _Attached({"tool": {"policy": "tool-calling", "question": "tool"}})
    kept = _Attached({"bucket": {"policy": "email-triage", "question": "bucket"}})
    assert Router(vega=sent).route("x", {"tool": {}}).model == VEGA_MODEL
    assert Router(vega=kept).route("x", {"bucket": {}}).model in ENCODERS

    class Broken(_Attached):
        def fitted_routes(self, questions):
            raise RuntimeError("cannot say")

    assert Router(vega=Broken()).route("x", lf.questions("tool-calling")).model in ENCODERS


def test_a_reader_name_lane_routes_no_shipped_workflow():
    # only the default reader carries the heads, and this distribution never builds it
    assert Router(vega="4b").route(STATE, lf.questions("tool-calling")).model in ENCODERS


def test_the_batch_sends_a_request_where_it_would_go_alone():
    tc, et = lf.questions("tool-calling"), lf.questions("email-triage")
    reqs = [
        {"state": STATE, "questions": tc},
        {"state": STATE, "questions": PLAIN},
        {"state": STATE, "questions": et},
        {"state": STATE, "questions": tc, "model": "english"},
    ]
    r = Router(vega=_Attached())
    batched = [d["model"] for d in r.route_batch(reqs)]
    alone = [r.route(q["state"], q["questions"], model=q.get("model")).model for q in reqs]
    assert batched == alone
    assert batched[0] == VEGA_MODEL and VEGA_MODEL not in batched[1:] and batched[3] == "english"
    off = Router(vega=_Attached(), vega_default=False)
    assert VEGA_MODEL not in [d["model"] for d in off.route_batch(reqs)]
    on = Router(vega=_Attached(), vega_default=True)
    assert [d["model"] for d in on.route_batch(reqs)] == [VEGA_MODEL] * 3 + ["english"]


@pytest.mark.parametrize(
    "value, want",
    [("", None), ("1", True), ("yes", True), ("0", False), (" No ", False), ("OFF", False)],
)
def test_laya_vega_default_is_read_when_the_argument_is_left_out(monkeypatch, value, want):
    monkeypatch.setenv("LAYA_VEGA_DEFAULT", value)
    assert Router(vega=_Attached()).vega_default is want
    assert Router(vega=_Attached(), vega_default=False).vega_default is False
    # without a lane there is nowhere to send it
    assert Router(vega_default=True).route(STATE, PLAIN).model in ENCODERS


def test_vega_default_is_keyword_compatible_with_local_files_only():
    r = Router(vega=_Attached(), vega_default=True, local_files_only=True)
    assert r.route(STATE, PLAIN).reason.startswith("vega_default is on")


def test_preload_with_vega_default_builds_the_lane_only():
    built = []
    r = Router(vega="4b", vega_default=True, auto_task_detection=True)
    r.load = built.append
    r.preload()
    assert built == [VEGA_MODEL, "typed-decisions"]
    built.clear()
    r = Router(vega="4b")
    r.load = built.append
    r.preload()
    assert sorted(built) == ["english", "multilingual", "typed-decisions"]


def test_the_mcp_server_preloads_what_routing_will_use(monkeypatch):
    pytest.importorskip("mcp.server.mcpserver")
    from laya_mlx.mcp import server

    monkeypatch.delenv("LAYA_MODELS", raising=False)
    assert server._preload_names(Router(vega=_Attached())) == ["english", "multilingual"]
    assert server._preload_names(Router(vega=_Attached(), vega_default=True)) is None
    monkeypatch.setenv("LAYA_MODELS", "english")
    assert server._preload_names(Router(vega=_Attached(), vega_default=True)) == ["english"]


# ----------------------------------------------------------------------------- the default
def test_no_checkpoint_named_is_the_english_encoder_without_a_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert wants_vega((), {}) is False
        assert wants_vega((), {"vegaml": None}) is False
    assert wants_vega((), {"vegaml": True}) is True
    assert type(Agent.__new__(Agent)) is Agent
    with pytest.raises(ValueError, match="requires official laya"):
        Agent(vegaml=True)
