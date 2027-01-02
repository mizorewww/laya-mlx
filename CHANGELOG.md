# Changelog

Each release names the upstream [Laya](https://github.com/NandhaKishorM/laya) revision whose host
behavior it follows. Detailed records live in [docs/](docs/README.md).

## 0.15.0 — 2027-01-02

Follows upstream **v0.7.2** (`15546aa3`). [Compatibility record](docs/UPSTREAM.md).

- **Forwarded emails keep their message:** `clean_email_body` no longer cuts at a quote header
  with nothing of the sender's own above it. A forward (Gmail, Outlook, Apple Mail's new
  `Begin forwarded message:`, Thunderbird's header block) or a reply written under the quote now
  keeps the request that follows the header, and still cuts the history below it.
- **Calibration records follow the caller's option order:** `records_from_labeled` un-permutes
  the logits of a question asked with `option_order`, so they line up with its `targets` row.
- **`Router.predict_batch` keeps typed keys apart upstream too:** requests whose question IDs or
  choice labels differ only in Python type (`1` and `"1"`) are scored in separate groups by
  upstream's `_question_key_types`. This package's deliberate divergence for the same defect is
  replaced by upstream's version; `_question_schema` is upstream's JSON string again.
- **Evaluation fixes:** `questions_fingerprint` tells a non-string choice key from its JSON round
  trip; `evaluate` batches rows with mixed-type question or choice keys only with identical
  schemas instead of raising or merging them; a tag repeated on one example counts it once in
  the tag slice; reports and `laya-mlx-evals run` warn when a built-in metric skipped labels of
  the wrong kind; `laya-mlx-evals compare` warns (without changing the verdict) when the
  confidence field behind a confidence metric changed between the two reports.
- Upstream's other v0.7.2 changes are `laya.vega` language detection, CI, and the TypeScript,
  Java, Go, Rust and .NET SDKs, none of which this package ships.

## 0.14.0 — 2026-12-29

Follows upstream **v0.7.1** (`ea0e4d3c`). [Compatibility record](docs/UPSTREAM.md).

- **Unreachable temperature buckets are reported:** a `temperature_by_options` key that
  `temp_bucket` can never build (a typo like `"choise:3-5"`, or an empty key) now raises a
  `RuntimeWarning` naming it when a checkpoint loads, when `load_calibration` or
  `apply_calibration_payload` installs a calibration, and when `lang_temperatures` overrides are
  resolved. The entry still loads as before; it simply never applied. New
  `common.TEMP_BUCKETS`, `unreachable_temperature_buckets` and
  `warn_unreachable_temperature_buckets`.
- **Reliability tables:** `laya_mlx.evals.reliability_table(confidences, corrects, bins=15)` and
  `EvalReport.reliability(dimension=None, bins=15)` return reliability-diagram rows (`lo`, `hi`,
  `count`, `mean_confidence`, `accuracy`, `gap`) whose count-weighted gaps add up to the ECE.
- **Router registration while a build runs:** `register()` replacing a source or `unregister()`
  during an in-flight `load()` of the same name now retires that build. Callers already waiting
  get its Agent, but it is never cached under the replacement's name, and every queued build
  keeps the source, revision and digests it was requested with. An attached vega agent evicted
  from the cache still decides routing for fitted heads without being reloaded.
- **`RemoteRouter` does not follow redirects**, so a POST and its API key are never replayed to
  another URL, and an unparsable `timeout=` (`True`, a string, an overflowing integer) raises
  `ValueError`.
- **Structured decisions tolerate malformed answers:** `decide()` omits a boolean or score field
  whose `noul`, `score` or `probabilities` are `null`, non-numeric, non-finite or not a mapping,
  instead of raising or reading `NaN` as `False`; reported confidences fall back to `0.0`.
- **`LayaToolSelector`** fails closed (to `fallback_tool`) on an overflowing or non-finite
  probability.
- **`OptionStabilityHook`** reads the option layout from `agent.cfg` (and `parallel_options`), so
  it runs rename-only probes on native parallel checkpoints.
- **`laya_mlx.fitted`** matches choice options ignoring case and spacing, as documented.
- Agno's remote router and guardrail now forward `task` and `lang_guess` in upstream itself; the
  deliberate divergence for them is removed.
- Upstream's other v0.7.1 changes are CUDA autocast weight caching and ONNX/PyTorch attention
  layout, `laya.vega`, and the TypeScript, Java, Rust and .NET SDKs, none of which this package
  ships.
- The pinned upstream revision moves to v0.7.1 in CI, the public API audit, benchmarks and
  documentation. New boundary regressions in `tests/test_upstream_071.py`.
- Validation: host, contract and native tests and the public API audit on the release source.
  Real-checkpoint validation was not re-run.

## 0.13.0 — 2026-12-10

Follows upstream **v0.6.0** (`a3f64e75`). [Compatibility record](docs/UPSTREAM.md).

- **`Router(vega_default=...)` and `LAYA_VEGA_DEFAULT`:** chooses where text goes when the Router
  has a vega lane. `None` (the default) keeps text on the encoders, with vega for media, long
  states, fitted heads and the shipped workflows below; `True` sends all text to vega, single
  requests and batches alike, unless `model=` or `task=` names an encoder; `False` keeps all text
  the encoders can read on them. Left out, it is read from `LAYA_VEGA_DEFAULT` (blank means
  unset; `0`, `false`, `no`, `off` mean `False`), so `laya-mlx-serve`, the router CLI and the MCP
  server switch without code. Without a lane it changes nothing.
- **`laya_mlx.fitted`:** upstream's catalogue of the 13 fitted policies that ship with laya
  (`names`, `questions`, `describe`, `match`, `router_match`, `sends_to_vega`). A Router with an
  attached official vega agent sends calls that ask a tool-calling, model-routing or
  ai-ops-triage question to it, where vega with its heads beat the English encoder; batched
  requests now go where they would go alone. The head matrices themselves need vegaml, so
  `FittedQuestion` and `heads_for` raise `ValueError` naming official laya.
- **Preload follows routing:** `Router.preload()` with `vega_default=True` and a lane builds only
  the lane (plus `typed-decisions` under `auto_task_detection`); the MCP server's empty
  `LAYA_MODELS` then lets the Router name it.
- **The English encoder is upstream's default again:** upstream 0.6.0 reverts `Agent()`/`load()`
  with no checkpoint named to `convaiinnovations/laya`, which is what this package already did.
  `wants_vega()` now matches upstream's rule as written, and the "not included" note on vega
  as the default is removed.
- Upstream's other v0.6.0 changes are in `laya.vega` (shipped heads answered by the engine,
  `fitted=`), its folded head matrices, Docker/Nix packaging and docs, none of which this
  package ships.
- The pinned upstream revision moves to v0.6.0 in CI, the public API audit, benchmarks and
  documentation. New boundary regressions in `tests/test_upstream_060.py`.
- Validation: host, contract and native tests and the public API audit on the release source.
  Real-checkpoint validation was not re-run.

## 0.12.0 — 2026-12-08

Follows upstream **v0.5.13** (`f6b464f3`). [Compatibility record](docs/UPSTREAM.md).

- **Router CLI refuses `--batch` with media:** `laya-mlx-router --batch FILE` combined with
  `--image`, `--audio` or `--video` now exits 2 with an error naming both, instead of silently
  dropping the media flag (and skipping the `--min-confidence` routing refusal).
- **`OptionStabilityHook` reads a single answer:** when an agent hands end hooks one answer dict
  rather than a list (as upstream's `VegaAgent.predict` does, for example through a
  `Router(vega=agent)` lane), the hook now attaches `reliability` and strips its probe answers
  instead of skipping the result.
- Upstream's other v0.5.13 changes are in `laya.vega` (bare yes/no questions in `fit`),
  `laya.policy` (naming the trusted key that signed), its checkpoint verifier and its TypeScript
  and Java ports, none of which this package ships.
- The pinned upstream revision moves to v0.5.13 in CI, the public API audit, benchmarks and
  documentation. New boundary regressions in `tests/test_upstream_0513.py`.
- Validation: host, contract and native tests and the public API audit on the release source.
  Real-checkpoint validation was not re-run.

## 0.11.1 — 2026-12-03

Follows upstream **v0.5.12** (`a105ae3e`). [Compatibility record](docs/UPSTREAM.md).

- No behavior changes. Upstream v0.5.12 adds one README line and a project URL naming
  Embedding Space, the lab behind laya; its host code, engine and tests are unchanged.
- The pinned upstream revision moves to v0.5.12 in CI, the public API audit, benchmarks and
  documentation.
- Validation: host, contract and native tests and the public API audit on the release source.
  Real-checkpoint validation was not re-run.

## 0.11.0 — 2026-12-02

Follows upstream **v0.5.11** (`36c02c42`). [Compatibility record](docs/UPSTREAM.md).

- **Agent errors are no longer retried:** `Router.predict` and `Router.predict_batch` pass `lang`
  (and `sort_by_length`) only to an agent whose `system_one` / `predict_batch` signature accepts
  it, instead of retrying without it on any `TypeError` that mentions the keyword. An inner
  helper's `TypeError` now reaches the caller after one call, and the language is never
  silently dropped.
- **Result-processing failures run the error hooks:** if usage aggregation or the confidence gate
  fails after inference (for example a cached result with an invalid `usage`), `on_error` and
  `on_predict_end` still run with that error, and an earlier prediction failure is not replaced.
- **Explicit vega routes report a repo:** `route(..., model="vega")` and `task="vega"` report the
  vega lane's reader as `repo`, as the automatic vega routes do, instead of `None`.
- **Router CLI media modes:** in `laya-mlx-router`, `--image`, `--audio` and `--video` count as
  answering modes, so `--min-confidence` is accepted beside them and `--explain` is refused
  instead of ignored.
- **Structured outputs:** `$ref` pointers with RFC 6901 escapes (`~1`, `~0`) resolve; duplicate
  boolean `enum` values are refused before collapsing to a yes/no field; a `type` union that
  is not an array of schemas is refused with its path; `answers_to_json` and `decide` omit a
  boolean or integer field whose answer has no value, or whose level index is outside the field,
  instead of returning `False`, the minimum or an out-of-range integer.
- **LangChain:** `LayaDecision` accepts `lang` and `min_confidence` and forwards them to the
  prediction.
- **Native runtime:** `Agent.warmup(shapes=...)` caps markers at `max_len - 2` and never builds a
  row wider than `max_len`. Checkpoint configs and `load_calibration` files saved with a UTF-8
  byte-order mark load.
- `laya-mlx-evals` messages quote file paths as `'path'` rather than with `repr`. Docstring updates
  follow upstream.
- Validation: host, contract and native tests and the public API audit on the release source.
  Real-checkpoint validation was not re-run.

## 0.10.1 — 2026-12-01

Follows upstream **v0.5.10** (`e799f059`). [Compatibility record](docs/UPSTREAM.md).

- No change from upstream host behavior. Upstream v0.5.9 and v0.5.10 are documentation releases:
  the README introduces vega and points to continuous learning at embedding.in; no code changes.
- Validation: host, contract and native tests and the public API audit on the release source.
  Real-checkpoint validation was not re-run.

## 0.10.0 — 2026-11-30

Follows upstream **v0.5.8** (`3ae0152e`). [Compatibility record](docs/UPSTREAM.md).

- **Open-bind warning:** `laya-mlx-serve` logs a warning at startup when it listens on a
  non-loopback address (including the default `0.0.0.0`) without a `LAYA_API_KEY`, since every
  request is then accepted unauthenticated. The default bind is unchanged and the key's value is
  never logged.
- **Structured choices use JSON spelling:** boolean options in `const`, `enum` and `Literal` fields
  are labeled `"true"`/`"false"` rather than `"True"`/`"False"`, matching the schema and upstream's
  TypeScript port. Answers with Python-spelled labels no longer match those options.
- **Off-option answers are omitted:** `answers_to_json` and `decide` drop a
  choice answer that names none of the field's options (or has no `choice`), instead of returning
  the raw label as a value the schema forbids. Its confidence and probabilities stay in the
  `decide(..., return_details=True)` detail maps.
- Upstream 0.5.7 removes `laya.Learner`, `laya.Escalator` and `laya.vllm_teacher`; this package
  never exported them.
- Validation: host, contract and native tests and the public API audit on the release source.
  Real-checkpoint validation was not re-run.

## 0.9.2 — 2026-11-26

Follows upstream **v0.5.5** (`8f445c62`). [Compatibility record](docs/UPSTREAM.md).

- No change from upstream host behavior. Upstream v0.5.5 is a documentation release: its README
  cites the accompanying paper at the top and drops duplicated sections; no code changes.
- Validation: host, contract and native tests and the public API audit on the release source.
  Real-checkpoint validation was not re-run.

## 0.9.1 — 2026-11-25

Follows upstream **v0.5.4** (`60a6ce91`). [Compatibility record](docs/UPSTREAM.md).

- **Agno remote routing hints:** `LayaAgnoRouter` and `LayaAgnoGuardrail` forward `task` and a
  string `lang_guess` to the remote server instead of raising `TypeError`, like the LangChain,
  CrewAI and LlamaIndex adapters.
- Sequential models on the CPU compute their action heads in FP32, as the parallel layout already
  did, avoiding FP16 rounding in every action score.
- Long local attention bounds its key/value work for padded and multi-row batches from a sequence
  length of 768, and converted shortlist embeddings are no longer copied.
- No change from upstream host behavior. Upstream v0.5.4 moves `laya.Learner`, `laya.Escalator`
  and `laya.vllm_teacher` to the separate, noncommercially licensed `vegaml-learn` package; they
  read with vegaml's reader and remain not included.
- Validation: host, contract and native tests and the public API audit on the release source.
  Real-checkpoint validation was not re-run.

## 0.9.0 — 2026-11-23

Follows upstream **v0.5.3** (`abefd7d9`). [Compatibility record](docs/UPSTREAM.md).

- **Short unaccented Spanish and Portuguese route multilingual:** language detection gains
  upstream's unaccented and closed-class Spanish and Portuguese stopwords (`puedo`, `estoy`,
  `despues`, `faco`, `qual`, ...), so accent-stripped tickets such as `no puedo entrar a mi cuenta`
  are no longer read as English, alone or beside English boilerplate in a structured state.
  Italian `qual` stays Italian, and English words such as `mis`, `dime` and `solo` stay English.
- Single-sequence encoder work is submitted to Metal while the graph is built, single-sequence
  CPU batches score in FP32 to avoid an MLX FP16 crash, and long local attention bounds its
  key/value work to each block's window.
- Upstream's vega choice-label folding and ONNX export verification apply to modules not
  shipped here.
- Validation: host, contract and native tests and the public API audit on the release source.
  Upstream's idle-window timing test failed on the runner, as it does on the pre-port commit.
  Real-checkpoint validation was not re-run.

## 0.8.1 — 2026-11-21

Follows upstream **v0.5.2** (`e150aa92`). [Compatibility record](docs/UPSTREAM.md).

- No change in behavior. Upstream v0.5.2 adds `laya.Escalator` and `laya.vllm_teacher`,
  re-exports of vegaml 0.18's teacher for its continuous learner; like `laya.Learner`, they read
  with vegaml's reader and are not included.
- Upstream's signed-policy tests nest their JSON deeper; `laya.policy` is not shipped.
- Validation: host, contract and native tests and the public API audit on the release source.
  Real-checkpoint validation was not re-run; no model or engine code changed.

## 0.8.0 — 2026-11-21

Follows upstream **v0.5.1** (`090c540e`). [Compatibility record](docs/UPSTREAM.md).

- **`load()` takes no checkpoint named:** `model_id_or_path` now defaults to `None`, as upstream,
  and still loads `convaiinnovations/laya`. Upstream 0.5.0 makes vega the default engine when no
  checkpoint is named; laya-mlx does not include the vegaml engine, so `Agent()` and `load()` keep
  the classic checkpoint (upstream's own behavior without vegaml) and do not warn.
- `laya_mlx.agent.wants_vega()` is ported: it answers `True` only for an explicit `vegaml=`, which
  `Agent` and `load` still refuse.
- Upstream's continuous learner (`laya.Learner`, a vegaml re-export) is not included.
- Upstream's `serve` suite now follows the installed uvicorn's log-level casing; it runs unchanged.
  Upstream's signed-policy hardening applies to `laya.policy`, which is not shipped.
- Validation: host, contract and native tests and the public API audit on the release source.
  Upstream's idle-window timing test failed on the runner, as it does against unmodified upstream.
  Real-checkpoint validation was not re-run; no model or engine code changed.

## 0.7.2 — 2026-11-19

Follows upstream **v0.4.37** (`d1282e79`). [Compatibility record](docs/UPSTREAM.md).

- No change in behavior. Upstream v0.4.36 and v0.4.37 change only upstream's README, package
  versions and Nix package; no host code or test suite this package mirrors changed.
- Validation: host, contract and native tests and the public API audit on the release source.
  Real-checkpoint validation was not re-run; no model or engine code changed.

## 0.7.1 — 2026-11-18

Follows upstream **v0.4.35** (`b1d65695`). [Compatibility record](docs/UPSTREAM.md).

- No change in behavior. Upstream v0.4.35 adds `route()` to its TypeScript HTTP client, which
  calls `POST /v1/route`; `laya-mlx-serve` has served that endpoint since 0.7.0, so the client
  works against it.
- Upstream's `hooks_api` suite now also checks that the TypeScript routing types stay outside the
  root exports; it runs unchanged here.
- Validation: host, contract and native tests and the public API audit on the release source.
  Real-checkpoint validation was not re-run; no model or engine code changed.

## 0.7.0 — 2026-11-16

Follows upstream **v0.4.34** (`80a1da1f`). [Compatibility record](docs/UPSTREAM.md).

- **Routing without inference:** `POST /v1/route` on `laya-mlx-serve`, and `explain` on the MCP
  `laya_route` and `laya_route_batch` tools, return the decision and its language diagnostic.
- **Router vega lane:** `Router(vega=agent)` sends images, audio, video, over-long states and
  questions with fitted heads to an already built vega agent. laya-mlx does not include the vegaml
  engine: `Agent(vegaml=True)`, `load(vegaml=True)` and `Router(vega=True)` raise, and the lane is
  off by default.
- **LangChain:** `LayaRouter(decision_policy="native")` follows an answer's `auto`/`review` route.
  `LayaToolSelector` accepts a per-bucket `min_confidence` map.
- **Stricter validation (may raise where 0.6.0 accepted input):** a non-integer `batch_size`,
  malformed checkpoint source pairs, decisions naming an agent or choice outside the list,
  non-array `anyOf`/`oneOf`, wide integers in calibration bins, and media keys in HTTP bodies.
- **Fixes:** temperatures, confidences and guard values written as integers wider than a double no
  longer crash a load or a decision; BOM-prefixed eval datasets and reports are read;
  `OptionStabilityHook` no longer counts a rename probe identical to the original question;
  an over-nested `LAYA_SHA256_DIGESTS` is a configuration error.
- **Faster:** calibration fitting is vectorized, and routing skips hook dispatch when no hook
  implements `on_route`.
- The server logs one warning per request when a state was truncated.
- Docs and tests: one evergreen `docs/UPSTREAM.md` replaces the per-version migration records;
  local tests that duplicated the pinned upstream suites were removed.
- Validation: 63/63 fixtures for all three checkpoints in FP32 and FP16 against the v0.4.34
  reference, 100 stable calls each. Performance figures were not re-measured for this release.

## 0.6.0 — 2026-10-29

Follows upstream **v0.4.17** (`fe9a6c35`).

- **Language routing:** `detect_language(..., explain=True)` reports why a language was chosen;
  updated Unicode script lookup and English/Vietnamese detection fixes.
- **Long documents:** answer attribution survives end hooks that reorder results; missing
  answers raise, and replaced or edited answers carry no misleading window attribution.
- **Stricter validation (may raise where 0.5.0 accepted input):** reliability calibration
  precision, malformed integration responses, evaluation cardinality and metric checks, confidence
  overflow and digest paths.
- **HTTP and CLI:** request-body deadlines, batch token budgets, configurable remote User-Agent,
  BOM-aware input files; the CLI reports read/encoding/JSON errors before loading a model.
- **Fix:** `predict_batch` no longer groups integer or boolean keys with their string equivalents
  (`1` vs `"1"`), which returned the wrong key types for later requests.
- **Fix:** with `hooks_concurrent=False`, a timed-out hook keeps the serialization lock until it
  exits, and a hook whose deadline passes while waiting is never called.
- Linux host-only CI job; the real-checkpoint validation harness targets v0.4.17.
- Validation: 63/63 fixtures for all three checkpoints in FP32 and FP16 against the v0.4.17
  reference, 100 stable calls each. Performance figures were not re-measured for this release.

## 0.5.0 — 2026-10-20

Follows upstream **v0.4.12** (`ffc14201`). [Qualification](docs/QUALIFICATION_0_4_12.md).

- Batch and long-text inference, structured decisions, hooks, calibration, evaluation, HTTP/MCP
  serving and LangChain/LlamaIndex/CrewAI/Agno integrations.
- `Router()` keeps two models resident by default (`max_loaded=1` restores the old limit).
- Scalar choice labels are accepted; invalid requests use upstream error types and messages.

## 0.4.0 — 2026-10-10

Selectively follows upstream **v0.4.1** (`1adc59f`).

- **Behavior change:** `Router()` defaults to `multilingual` for undecided text, including short
  inputs such as `"refund me"`. Use `Router(default="english")` for the previous fallback.
- Custom checkpoint registration (`register`, `unregister`, `models=`), concurrent-safe lifecycle,
  and MLX buffer-cache release on eviction.
- `min_confidence` gate with per-bucket thresholds; `predict_tournament` for large choice sets.
- Checkpoints with `"option_layout": "parallel"` are supported end to end.
- Language detection no longer treats all-capital acronyms as French or Spanish.
- [Validation report](benchmarks/results/upstream-v041-validation.json): 378/378 argmax agreements.

## 0.3.0 — 2026-10-02

Selectively follows upstream `4aa6761` (v0.3.23 source tree).

- Conversation-list states keep their newest tokens when context fills.
- `noul` criteria accept only `false`/`true` keys; optional `labels=` changes the displayed words.
- `answer_confidence` on every answer; `usage` reports state truncation and colliding option spans.
- Calibration temperatures are clamped to `[0.5, 5.0]` (upstream v0.3.5).
- Email cleaning keeps ordinary requests and recognizes multilingual footers.

## 0.1.0 – 0.2.0 — 2026-09-19 to 2026-09-22

Initial MLX port: native encoder and decision heads, pre-converted checkpoints and benchmarks.
These releases predate the repository's version tags.
