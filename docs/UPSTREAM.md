# Upstream compatibility

Host behavior follows [NandhaKishorM/laya](https://github.com/NandhaKishorM/laya) **v0.7.1**
(`ea0e4d3c9a319372534542f9f66cae4b3a1a23c9`). CI checks that commit out into `.upstream`, runs its
unchanged host suites against this package, and audits the public API against it. This page is
the current record; what each release changed is in the [changelog](../CHANGELOG.md).

## What is native

MLX owns model construction, weight conversion, tensor execution, streams, `compile`, dtypes, row
batching and prefix caching. Everything else (prompts, validation, routing, hooks, calibration,
evaluation, CLI, HTTP, MCP and the framework integrations) is upstream's host code under the
`laya_mlx` namespace, with upstream `cli.py` as `router_cli.py` and the host half of `agent.py` in
`runtime.py`.

- `Agent` defers MLX, model and tokenizer imports until construction or execution, so host
  validation and signature inspection run on Linux. Construction and forward require MLX; no fake
  MLX module or numerical emulation is installed for tests.
- `backend` and `dtype_for()` report MLX. `set_backend()` raises; TileLang `accelerate()` returns
  `False` (raises with `strict=True`).
- `embed_fn_from_agent` validates `tok`/`model.encoder` before importing MLX and keeps native mean
  pooling. Like [upstream's tokenizer call](https://github.com/NandhaKishorM/laya/blob/ea0e4d3c9a319372534542f9f66cae4b3a1a23c9/laya/shortlist.py#L271-L278),
  it truncates through the tokenizer, preserving special tokens, on a private copy of it.
  The native keyword `bucket_by_length=True` groups similar lengths within `batch_size` and
  restores input order, reducing padding for long queries mixed with short labels. It defaults
  to `False`: batch-shape rounding can reorder near-tied candidates, particularly in FP16.
- The final decision-head layer keeps full QKV projections and attention, but computes its output
  projection and FFN only for CLS and option-marker positions, which are the outputs inference
  reads. This preserves the mathematical dependencies; changed projection shapes can affect
  floating-point rounding. `tests/test_selected_head.py` checks selected outputs against the full
  head, including zero head layers, padding, FP32/FP16 and compilation.
- For eager FP16 Metal inference with sequential option layout, eligible sliding-attention
  layers bound each query block's key/value range at sequence lengths of 768 or more,
  including padded batches. Valid queries keep their inclusive window; padded queries
  always allow self-attention so every block slice has at least one unmasked key.

## Not included

These exist upstream and are refused by name here rather than emulated:

| Upstream feature | Here |
|---|---|
| PyTorch/CUDA/TileLang backends, `torch.compile` controls, ONNX (`onnx_path`, `ONNXAgent`) | `ValueError` naming official laya |
| Training and fine-tuning CLI | Not shipped |
| vegaml engine: `Agent(vegaml=...)`, `load(vegaml=...)`, `VegaAgent`, `laya.vega`, `laya.video`, `laya.policy` | `vegaml=None`/`False` are accepted; any other value raises `ValueError`. `VegaAgent` is not exported and `vegaml`/`cryptography` are not dependencies |
| Fitted head matrices (`laya/fitted/data/*.npz`), `laya.fitted.FittedQuestion` and `heads_for` | `laya_mlx.fitted` ships upstream's `index.json` and its catalogue, matching and routing functions unchanged; `FittedQuestion` and `heads_for` (for a matching question) raise `ValueError` naming official laya |
| Router vega lane built by the Router (`Router(vega=True)`, a reader name, or `"auto"` with vegaml installed) | `"auto"` never turns the lane on. `vega=True` raises `ImportError`. A reader name routes like upstream (no shipped workflow, as upstream for a non-default reader; `vega_default=True` still sends text to it) but raises `ImportError` when loaded |
| CPU sliding-window and packed-head fast paths in `DecisionModel`, `LAYA_CUDA_AMP` parsing | PyTorch execution details; the MLX model is unchanged |
| `agno<4` | The extra still pins `agno<2`; newer Agno majors were not tested here |

The lane itself is ported: `Router(vega=agent)` accepts an already built agent, for example
official `laya.Agent(vegaml=True)`, and then routes `image=`/`audio=`/`video=`, states past
`vega_over_tokens`, questions with fitted heads, the workflows `laya_mlx.fitted.sends_to_vega`
names (through the agent's `fitted_routes`) and, with `vega_default=True`, all text to it exactly
as upstream does. `Agent()`, `load()` and `load(None)` load `convaiinnovations/laya`, upstream's
default again since v0.6.0. Without a lane,
media arguments raise `ValueError`, and `laya-mlx-serve` and `RemoteRouter` refuse media as upstream.

## Deliberate divergences

These fix defects that upstream v0.7.1 still has. Each keeps upstream's public API and is pinned
by its own regression tests.

| Behavior | Upstream v0.7.1 | MLX | Tests |
|---|---|---|---|
| Long-text window tokens | Decodes and re-encodes each window, which can add tokens and truncate its tail | Window objects reuse their original tokens; plain strings returned by hooks are re-encoded. Attribution still follows upstream's text-equality check | `tests/test_window_embedding_integrity.py` |
| Embedding cache invalidation | In-flight embeddings can repopulate a cleared cache | A generation counter prevents old calls from writing into the new cache | `tests/test_window_embedding_integrity.py` |
| Parallel checkpoint warmup | Synthetic batches omit option layout tensors | Include shared position IDs and isolated option IDs so native parallel models can warm up, including automatic compiled warmup | `tests/test_warmup.py` |
| `Router.predict_batch` grouping | Schemas serialized with `json.dumps`, so key `1` and `"1"` (or `True` and `"true"`) share a group and later requests receive the first request's key types | Grouping signature keeps Python key types and insertion order; equal schemas still share a batch | `tests/test_batch_key_types.py` |
| Serial hook timeout (`hooks_concurrent=False`) | The caller releases the lock when a hook times out while the hook is still running, so later serial hooks can overlap it | The worker holds the lock until the hook exits; `hooks_timeout` includes the lock wait, and a hook whose deadline passes while waiting is never invoked | `tests/test_hook_serialization.py` |

When an upstream release fixes one of these, adopt upstream's version and remove the row.

## v0.6.0 → v0.7.1 file inventory

`git diff v0.6.0 v0.7.1 -- laya tests` reports unreachable `temperature_by_options` buckets,
adds reliability tables to the eval report, retires an in-flight Router build when its
registration is replaced or removed, hardens `RemoteRouter`, structured projection and the tool
selector against malformed input, and caches CUDA autocast weights. Most of the release is
upstream's TypeScript, Java, Rust and .NET SDKs, docs and CI. The classic engine and
decision-head math do not change.

| Upstream file | Port | Scope |
|---|---|---|
| `laya/common.py` | `laya_mlx/common.py` | `TEMP_BUCKETS`, `unreachable_temperature_buckets`, `warn_unreachable_temperature_buckets`, and the warning in `resolve_lang_temperatures`, merged unchanged. The `_DynamicMultiheadAttention` layout change is PyTorch/ONNX-only and not shipped. |
| `laya/agent.py` | `laya_mlx/common.py` (`read_temperatures`) | The checkpoint-load warning for unreachable buckets, raised from `Agent.__init__` before the clamp warning as upstream does. `_cast_once`, `_forward_model` and the CUDA OOM cast drop are PyTorch execution details; not ported. |
| `laya/onnx_agent.py` | — | The same load warning on `ONNXAgent`; ONNX is refused here. |
| `laya/calibrate.py` | `laya_mlx/calibrate.py` | `_install_temperatures` warns about unreachable buckets; merged unchanged. |
| `laya/evals.py` | `laya_mlx/evals.py` | `reliability_table` and `EvalReport.reliability`; merged unchanged. |
| `laya/router.py` | `laya_mlx/router.py` | `_InFlightBuild.retired`/`agent`, `_retire_locked`, `_drop_locked`, `_checkpoint_config`, the new `load`/`register`/`unregister`/`_unload_key`/`unload`, and `_vega_for_routing` for an evicted attached lane. Merged as upstream wrote it; `_drop_locked` releases memory through MLX `clear_cache()` instead of the Torch allocators. |
| `laya/mcp/remote.py` | `laya_mlx/mcp/remote.py` | No redirects on a private opener; `timeout` validation. Merged unchanged. |
| `laya/structured.py` | `laya_mlx/structured.py` | `_answer_number` and the malformed-answer branches of `_project`/`_details`; merged unchanged. |
| `laya/hooks.py` | `laya_mlx/hooks.py` | `OptionStabilityHook._detect_layout` reads `agent.cfg`, then `config`, then `parallel_options`; reordered range checks. Merged unchanged. |
| `laya/integrations/tools.py` | `laya_mlx/integrations/tools.py` | Overflowing and non-finite probabilities fail closed; merged unchanged. |
| `laya/integrations/agno.py` | `laya_mlx/integrations/agno.py` | `_call_remote` forwards `task` and `lang_guess`, as this package already did; the divergence row is removed and the docstring merged. |
| `laya/fitted/__init__.py` | `laya_mlx/fitted/__init__.py` | Case- and spacing-insensitive choice fingerprints and `_label_index`; `FittedQuestion` still refuses before reading labels. |
| `laya/vega.py` | — | vegaml engine; refused here. |
| `laya/__init__.py` | `laya_mlx/__init__.py` | Version bump only. |
| `tests/test_router.py`, `test_router_vega.py`, `test_evals.py`, `test_structured.py`, `test_mcp_remote.py`, `test_tools.py`, `test_hooks.py`, `test_option_stability.py`, `test_agno.py`, `test_confidence.py` | `tests/test_official_host.py` | New assertions run unchanged through the adapter. |
| `tests/test_audit_regressions.py`, `tests/test_calibration_persistence.py` | `tests/test_upstream_071.py` | Not run whole (Torch fixtures). The unreachable-bucket cases (language overrides, calibration payloads, checkpoint load) and the restyled fitted-label cases are mirrored without Torch or vegaml. |
| `tests/test_fitted.py`, `tests/test_vega.py`, `tests/test_runtime_fixes.py`, `tests/test_attention_dynamic_shapes.py` | — | vegaml, CUDA cast and PyTorch attention cases; not applicable. |
| `sdk/`, `docs/`, `README.md`, `.github/`, `pyproject.toml` | — | Other-language SDKs, docs, CI and packaging; not mirrored. |

The "Agno remote routing hints" divergence is removed: upstream v0.7.1 forwards both hints
itself. `tests/test_agno_remote.py` stays as a regression. `tests/test_upstream_071.py` runs in
the Linux host job beside the earlier boundary regressions.

## How upstream assertions run

`tests/test_official_host.py` runs 34 pinned upstream suites through
`scripts/run_official_test.py`, which rewrites the `laya` namespace and mock targets and nothing
else: assertions, expected values, public model names and timing thresholds are upstream's. This pin
adds Router retirement, reliability-table, structured, remote and tool-selector assertions to the
existing suites, which run unchanged.
`tests/test_official_contract.py` adds AST equality for host methods, differential runs against
upstream on identical inputs, and the native MCP suite.
The AST checks normalize only the two token-preserving expressions in `_encode_state` and
`predict_long`; the rest of both methods remains pinned. The MCP cache fixture translates the
Torch tokenizer to the native interface, including cloning and truncation, with shared call
records so all upstream cache assertions remain unchanged.

Excluded as backend-specific:

- ONNX blocks in the hooks, hooks API, evals API, structured and confidence suites; `VegaAgent` in
  the hooks API signature loop.
- Six TileLang/PyTorch padding checks in the confidence suite.
- Four serve tests and one MCP test asserting Torch device, thread or status behavior.
- The training CLI help assertion.
- One `router_vega` test that needs vegaml installed to turn the lane on by itself, and one
  `langchain_native_policy` test that imports `laya.vega`.

Upstream's full `test_calibrate.py`, `test_revision_pinning.py`, `test_predict_long.py`,
`test_predict_batch.py`, `test_temperature_loading.py` and `test_shortlist.py` mix host assertions
with Torch or ONNX fixtures and are not run whole. Their changed host behavior is covered by
`tests/test_upstream_0417.py`, `tests/test_upstream_0434.py` and the native tests.

Some upstream assertions read upstream's docs and examples, so the pinned checkout must be
complete, not only `laya/` and `tests/`.

### Idle-window timing

Upstream's `test_idle_window_starts_after_worker_finishes_even_on_cancel_or_failure` observes a
100 ms no-unload window against a 200 ms idle threshold and can fail on a busy hosted runner. The
same assertion failed against unmodified upstream on the same runner
([run](https://github.com/mizorewww/laya-mlx/actions/runs/39355649931)). The assertion and timeout
are unchanged here; CI runs host contracts in their own process first and, on failure, reruns the
original upstream test for comparison.

## Validation for 0.14.0

Automated port run (macOS arm64 runner, `LAYA_MLX_TEST_DEVICE=cpu`) on the release source:

| Check | Result |
|---|---|
| `pytest -q tests/test_official_host.py tests/test_official_contract.py` | 76 passed, 1 failed (`serve`: the idle-window assertion below, which also failed on the commit before this port and against unmodified upstream on the same runner). An earlier run in the same job, before the pin and documentation edits, passed 77/77 |
| `pytest -q tests/test_parallel_layout.py` | 11 passed |
| `pytest -q tests/test_runtime.py` | 25 passed |
| Remaining native and integration tests (including `tests/test_upstream_071.py`) | 396 passed, 1 skipped |
| `scripts/audit_public_api.py --package laya_mlx` | 368 surface entries, 0 unclassified differences |
| `ruff check .`, `ruff format --check .`, `compileall` | Passed |
| `python -m build` | Built wheel and sdist |

The idle-window serve assertion described above failed in this run before and after the port and
against unmodified upstream (`PYTHONPATH=.upstream pytest .upstream/tests/test_serve.py -k
idle_window`) on the same runner; every other upstream serve assertion passed.

Real-checkpoint validation (`python -m benchmarks.validate --repeats 100`) and the wheel smoke
test from a clean inference-only environment were not run for this release; they run locally on
Apple silicon. The last real-checkpoint run was for 0.7.0 against the v0.4.34 reference: 63/63
argmax agreement for all three checkpoints in FP32 and FP16, 100 stable calls each. The upstream
engine has not changed since v0.4.34 (v0.5.11, v0.5.13, v0.6.0 and v0.7.1 change host code only; v0.5.12 changes no code), but 0.9.0 and 0.9.1 change
native execution (pipelined single-sequence encoding, FP32 scoring on the CPU including sequential
action heads, bounded long local attention for padded and batched inputs), which has not yet been
validated against real checkpoints. 0.11.0 changes `warmup` only for shapes whose tokens or markers exceed `max_len`;
0.11.1 changes no code; 0.12.0, 0.13.0 and 0.14.0 change host code only.

Performance and memory were not re-measured; [BENCHMARKS.md](../BENCHMARKS.md) describes the
revisions it names. Remote CI runs the same suites on Linux (host only) and macOS 26.

## Reproduce

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e '.[dev,serve,mcp,structured]'
git clone https://github.com/NandhaKishorM/laya .upstream
git -C .upstream checkout ea0e4d3c9a319372534542f9f66cae4b3a1a23c9
.venv/bin/pytest -q tests/test_official_host.py tests/test_upstream_0417.py tests/test_upstream_0434.py \
  tests/test_upstream_051.py tests/test_upstream_052.py tests/test_upstream_053.py \
  tests/test_upstream_058.py tests/test_upstream_0511.py tests/test_upstream_0513.py \
  tests/test_upstream_060.py tests/test_upstream_071.py
.venv/bin/python scripts/audit_public_api.py --package laya_mlx
```

That is the Linux host check. Native tests, real-checkpoint validation and benchmarks need Apple
silicon; see [CONTRIBUTING.md](../CONTRIBUTING.md).
