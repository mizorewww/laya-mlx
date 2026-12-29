"""Fitted heads that ship with laya, and the routing that sends each question to one.

Ported from upstream laya 0.7.1. This MLX distribution has no vegaml engine, so it ships the
catalogue (``data/index.json``: every policy's question sheet, how it was fitted and what it
scored) and the matching and routing that read it, but not the folded head matrices:
:class:`FittedQuestion` and :func:`heads_for` raise ``ValueError`` naming official laya. A
``laya_mlx.Router`` with an attached official ``laya.Agent(vegaml=True)`` routes the workflows
below to that agent exactly as upstream's Router does.

Upstream's description follows.

vega answers any typed question zero-shot. For the questions in this module laya also carries a
head fitted on labelled rows and a calibration measured on rows that head never saw, and a vega
agent uses them by itself: ask one of these questions and the answer comes from its fitted head
instead of the engine, with the head's calibrated probabilities, conformal set and route.

    import laya
    agent = laya.Agent(vegaml=True)                        # vega; laya.Agent() is the encoder
    sheet = laya.fitted.questions("tool-calling")          # the questions the heads were fitted on
    agent.predict("refund order 99120 in full to the original card", sheet)
    # answers["tool"]["readout"] == "head", answers["tool"]["fitted"]["policy"] == "tool-calling"

``laya.Router`` reads text with laya's encoder checkpoints, and sends a call to vega by itself
when it asks a question of a workflow where vega with these heads beat the English encoder by ten
points or more on held-out records, every question of the workflow counted (:func:`sends_to_vega`;
tool-calling, model-routing and ai-ops-triage in this release). On the other workflows the encoder
did as well or better, so their questions stay on the encoders unless the Router is built with
``vega_default=True``. :func:`describe` gives both counts for every workflow.

Routing is per question and decided by what the question asks, never by its id. A question goes
to a fitted head when its type, its instructions and every one of its options read the same as
the fitted question's (letter case and spacing aside); the option order and the question id are
free. Anything else, including a fitted question with one word changed, is answered by the engine
exactly as before, because a head reads features built from the question's own wording and has
never seen any other wording. A question you fitted a head for yourself (``fit``) or calibrated
yourself (``calibrate``, ``load_calibration``) keeps yours.

The heads were fitted on the vega-U root reader (Qwen3.5-0.8B) and only that engine and reader
use them; ``laya.Agent(vegaml="4b")`` and other readers answer every question zero-shot.
``laya.Agent(vegaml=True, fitted=False)`` turns the routing off.

:func:`names` lists what ships, :func:`describe` says how each was fitted and what it scored on
held-out records against zero-shot and against the encoder, :func:`match` says which of your
questions a vega agent would answer with a head, and :func:`router_match` which of them make a
Router choose vega, all without loading a model.
"""

import copy
import functools
import json
import os
import threading
from typing import Any, Dict, List, Mapping, Optional, Tuple

__all__ = [
    "names",
    "questions",
    "describe",
    "match",
    "router_match",
    "sends_to_vega",
    "FittedQuestion",
]

_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
_lock = threading.Lock()


@functools.lru_cache(maxsize=1)
def _index() -> Dict[str, Any]:
    path = os.path.join(_DATA, "index.json")
    if not os.path.exists(path):
        return {"format": "laya-fitted/1", "policies": {}}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def names() -> List[str]:
    """Every fitted policy that ships with this release, by name."""
    return sorted(_index()["policies"])


def _policy(name: str) -> Dict[str, Any]:
    pols = _index()["policies"]
    if name not in pols:
        raise KeyError(
            "no fitted policy named %r; laya ships %s" % (name, ", ".join(sorted(pols)) or "none")
        )
    return pols[name]


def questions(name: str) -> Dict[str, Dict[str, Any]]:
    """The question sheet a policy's heads were fitted on, in laya's spelling, ready for
    ``predict``. Ask these word for word to be answered by the fitted heads; a subset is fine."""
    out = {}
    for qid, q in _policy(name)["questions"].items():
        q = copy.deepcopy(q)
        if q["type"] == "boolean":
            q["type"] = "noul"
        if q.get("criteria") is None:
            q.pop("criteria", None)
        out[qid] = q
    return out


def describe(name: str) -> Dict[str, Any]:
    """What a policy is, how it was fitted, and what it scored against zero-shot on held-out
    records, as plain data."""
    p = _policy(name)
    return copy.deepcopy(
        {k: v for k, v in p.items() if k != "heads"}
        | {
            "heads": {
                q: {k: v for k, v in h.items() if k not in ("calibration", "band")}
                for q, h in p["heads"].items()
            },
            "reader": _index().get("reader"),
            "engine_sha256": _index().get("engine_sha256"),
        }
    )


# ----------------------------------------------------------------------------- matching
def _norm(text: Any) -> str:
    return " ".join(str(text or "").split()).casefold()


def _label_index(labels: List[str], label: str) -> int:
    """Find a head column by option label, ignoring letter case and spacing as promised."""
    try:
        return labels.index(label)
    except ValueError:
        pass
    folded = _norm(label)
    for i, candidate in enumerate(labels):
        if _norm(candidate) == folded:
            return i
    raise ValueError("%r is not one of %r" % (label, labels))


def _vega_question(q: Mapping) -> Dict[str, Any]:
    """One question in vegaml's vocabulary, whichever spelling it came in."""
    t = q.get("type")
    if t in ("noul", "boolean"):
        crit = q.get("criteria")
        lab = q.get("labels")
        out: Dict[str, Any] = {"type": "boolean", "instructions": q.get("instructions")}
        if isinstance(crit, Mapping):
            out["criteria"] = dict(crit)
        elif isinstance(lab, Mapping):
            out["criteria"] = {"false": lab.get("false", "no"), "true": lab.get("true", "yes")}
        return out
    crit = q.get("criteria")
    if t == "choice" and not isinstance(crit, Mapping):
        crit = {str(c): None for c in (crit or [])}
    return {"type": t, "instructions": q.get("instructions"), "criteria": crit}


def fingerprint(q: Mapping) -> Optional[Tuple]:
    """What a question asks, as a hashable value: two questions with the same fingerprint read
    the same to the engine up to letter case, spacing and option order. None for a question
    this module cannot read."""
    try:
        v = _vega_question(q)
    except Exception:
        return None
    t = v["type"]
    ins = _norm(v.get("instructions"))
    crit = v.get("criteria")
    if t == "boolean":
        names_ = {str(k).lower(): _norm(d) for k, d in (crit or {}).items()}
        if names_ in ({}, {"false": "no", "true": "yes"}):
            names_ = {}
        return ("boolean", ins, tuple(sorted(names_.items())))
    if t == "score":
        if not isinstance(crit, (list, tuple)):
            return None
        return ("score", ins, tuple(_norm(c) for c in crit))
    if t == "choice":
        if not isinstance(crit, Mapping):
            return None
        return ("choice", ins, tuple(sorted((_norm(k), _norm(d)) for k, d in crit.items())))
    return None


@functools.lru_cache(maxsize=1)
def _table() -> Dict[Tuple, Tuple[str, str]]:
    out: Dict[Tuple, Tuple[str, str]] = {}
    for name, p in _index()["policies"].items():
        for qid, q in p["questions"].items():
            if qid not in p.get("heads", {}):
                continue  # a sheet question that did not earn a shipped head stays zero-shot
            fp = fingerprint(q)
            if fp is not None and fp not in out:
                out[fp] = (name, qid)
    return out


def match(questions_: Mapping[str, Mapping]) -> Dict[str, Dict[str, str]]:
    """Which of these questions a fitted head would answer: ``{qid: {"policy", "question"}}``.

    Needs no model, so a router can decide where a request goes before anything is loaded.
    The reader check happens on the agent: on a reader other than the one the heads were
    fitted on, nothing is routed whatever this says."""
    out = {}
    table = _table()
    for qid, q in (questions_ or {}).items():
        if not isinstance(q, Mapping):
            continue
        hit = table.get(fingerprint(q))
        if hit is not None:
            out[qid] = {"policy": hit[0], "question": hit[1]}
    return out


def sends_to_vega(name: str) -> bool:
    """Whether a Router whose text default is the encoders sends this workflow's calls to vega:
    true when vega with these heads beat laya's English encoder by ten points or more on the
    held-out records (``describe(name)["versus_encoder"]``)."""
    return bool(_policy(name).get("router_sends_to_vega"))


def router_match(questions_: Mapping[str, Mapping]) -> Dict[str, Dict[str, str]]:
    """The part of :func:`match` a Router acts on by itself: the questions whose workflow
    :func:`sends_to_vega`. One of them is enough to send the whole call to vega, where the
    call's other questions are answered by their own heads or zero-shot."""
    return {qid: hit for qid, hit in match(questions_).items() if sends_to_vega(hit["policy"])}


# ----------------------------------------------------------------------------- heads
_NO_HEADS = (
    "the fitted head matrices run on vegaml's engine, which ships with official laya and not "
    "with this MLX distribution: pip install -U laya and use laya.Agent(vegaml=True)"
)


def _arrays(name: str):
    raise ValueError(_NO_HEADS)


def _labels(vq: Mapping) -> List[str]:
    t = vq["type"]
    if t == "boolean":
        return ["false", "true"]
    if t == "score":
        return [str(i) for i in range(len(vq["criteria"]))]
    return [str(k) for k in vq["criteria"]]


class FittedQuestion:
    """One caller question matched to one shipped head, with the head's columns in the caller's
    option order. ``head()`` builds the object vegaml's ``Vega.heads`` holds."""

    def __init__(self, policy: str, question: str, labels: List[str]):
        p = _policy(policy)
        arrays = _arrays(policy)  # refused here: see the module docstring
        h = p["heads"][question]
        order = [_label_index(h["labels"], lab) for lab in labels]
        self.policy, self.question, self.labels = policy, question, list(labels)
        self.A = arrays["%s::A" % question][:, order]
        self.a0 = arrays["%s::a0" % question][order]
        self.cv = h.get("cv")
        self.engine_accuracy = h.get("engine_accuracy")
        self.calibration = dict(h["calibration"]) if h.get("calibration") else None
        if self.calibration is not None and "labels" in self.calibration:
            # Re-key the calibration onto the caller's spelling and order too: vegaml's
            # canon_probs matches a head answer's probability keys against these labels, so a
            # restyled option (" Approve ") would otherwise name no option and raise.
            self.calibration["labels"] = list(labels)
        self.band = dict(h["band"]) if h.get("band") else None
        self.source = p.get("source")  # how the head was fitted, in plain words

    def head(self):
        """A vegaml head reading ``softmax(x @ A + a0)``: the fitted head with its standardising,
        projection and classifier multiplied out into one matrix, which is the same function."""
        import numpy as np
        from vegaml.ttt import TTTHead

        k = self.A.shape[1]
        h = TTTHead(self.labels, k=k, l2=0.0)
        h.mu = np.zeros(1, dtype=np.float32)
        h.sd = np.ones(1, dtype=np.float32)
        h.c = np.zeros(1, dtype=np.float32)
        h.P = self.A
        h.s = np.ones(k, dtype=np.float32)
        h.W = np.eye(k, dtype=np.float32)
        h.b = self.a0
        h.ready = True
        h.engine_accuracy = self.engine_accuracy
        return h

    def describe(self) -> Dict[str, Any]:
        return {"policy": self.policy, "question": self.question}


def heads_for(vega_questions: Mapping[str, Mapping], skip=()) -> Dict[str, FittedQuestion]:
    """The caller's questions (vegaml vocabulary) that a shipped head answers, minus ``skip``."""
    out: Dict[str, FittedQuestion] = {}
    for qid, hit in match(vega_questions).items():
        if qid in skip:
            continue
        out[qid] = FittedQuestion(
            hit["policy"], hit["question"], _labels(_vega_question(vega_questions[qid]))
        )
    return out


def compatible(engine) -> Tuple[bool, str]:
    """Whether a loaded engine is the one the shipped heads were fitted on, and why not."""
    idx = _index()
    want_reader = idx.get("reader")
    cfg = getattr(engine, "cfg", {}) or {}
    reader = cfg.get("backbone_name")
    if want_reader and reader != want_reader:
        return False, "the fitted heads were fitted on reader %s; this agent reads with %s" % (
            want_reader,
            reader,
        )
    want = idx.get("engine_sha256")
    if want:
        try:
            got = engine.base_sha256()
        except Exception:
            got = None
        if got and got != want:
            return False, "the fitted heads were fitted on engine %s; this agent's engine is %s" % (
                want[:12],
                got[:12],
            )
    return True, "reader %s, engine %s" % (reader, (want or "")[:12])
