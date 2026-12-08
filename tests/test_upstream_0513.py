"""v0.5.13 boundary regressions that run without native MLX or model weights."""

import pytest

from laya_mlx import router_cli
from laya_mlx.hooks import OptionStabilityHook, PredictContext


@pytest.mark.parametrize("flag", ["--image", "--audio", "--video"])
@pytest.mark.parametrize("extra", [[], ["--min-confidence", "0.5"], ["--predict"]])
def test_cli_batch_is_refused_beside_media(flag, extra, tmp_path, monkeypatch, capsys):
    path = tmp_path / "requests.txt"
    path.write_text("my card was charged twice\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr(router_cli, "run_batch", lambda lines, args: calls.append(lines) or 0)
    monkeypatch.setattr(router_cli, "run", lambda text, args: calls.append(text) or 0)
    assert router_cli.main(["--batch", str(path), flag, "sample.bin"] + extra) == 2
    err = capsys.readouterr().err
    assert "--batch" in err and flag in err
    assert calls == []


def test_option_stability_hook_reads_a_single_answer_dict():
    # VegaAgent.predict hands end hooks its one answer, not a list of them.
    hook = OptionStabilityHook(accept=0.85, escalate=0.60, n_shuffles=0, relabel=False)
    q = {"dept": {"type": "choice", "instructions": "x", "criteria": ["billing", "technical"]}}
    ctx = PredictContext(states=["s"], questions=dict(q))
    hook.on_predict_start(ctx)
    answers = {}
    for qid, vq in ctx.questions.items():
        # the same option wins in every order
        probs = {lab: 0.9 if lab == "billing" else 0.1 for lab in vq["criteria"]}
        answers[qid] = {"type": "choice", "choice": "billing", "probabilities": probs}
    ctx.results = {"answers": answers}
    hook.on_predict_end(ctx)
    assert list(ctx.results["answers"]) == ["dept"], "the probe answers must not reach the caller"
    reliability = ctx.results["answers"]["dept"]["reliability"]
    assert reliability["n_variants"] == 2
    assert reliability["distinct_choices"] == ["billing"]
