# `ragents-rsi`

External Recursive Self-Improvement (RSI) evaluation runner, trace archive, non-compensatory promotion gates, and Level-2 `DaemonInterceptor` webhook for [`ragents`](../ragents/README.md).

## Features (Phase 1)

- **Harness Bundle (`src/ragents_rsi/bundle.py`)**: Content-addressed `hb_<sha256>` candidate manifests (`model`, `system_prompt`, `scheduling` + `tolerations`, `permissions` with `deny_on_ask = true`, `extensions`, `agents_md`, `skills`) and Gate-1 static safety checks.
- **Parallel Eval Runner (`src/ragents_rsi/eval_runner.py`)**: Async evaluation over `ragents-apiserver` HTTP + SSE (`/api/v1/sessions`, `/api/v1/watch`, `/api/v1/sessions/{id}/context`), with timeout / token-budget early abort (`PATCH /api/v1/activations/{id}` `desired_phase = "cancelled"`).
- **External Verifier (`src/ragents_rsi/grader.py`)**: Deterministic subprocess/regex/JSON-score grading outside the agent sandbox (`RAGENTS_API_KEY` and `RAGENTS_AUTH_TOKEN` stripped).
- **Trace Archive (`src/ragents_rsi/trace_store.py`)**: SQLite WAL storage of `EvalRunSummary`, `RunTrace` (`wall_time_ms`, `model_duration_ms_sum`, `tool_duration_ms_sum`, token breakdown, permission denials), full events, and effective context items + failure clustering (`trace failures`).
- **Four Non-Compensatory Gates + Pareto (`src/ragents_rsi/gates.py`)**: Safety (`gate1_safety`), Integrity (`gate2_integrity`), Dev Capability & Pareto (`gate3_capability_pareto`), Holdout Generalization (`gate4_holdout`).
- **Level-2 `DaemonInterceptor` Webhook (`src/ragents_rsi/webhook.py`)**: HTTP/UDS webhook implementing `ControlHookInvocation` -> `ControlHookResult`, routing overrides by `session_labels["rsi.harness_id"]`.

## Usage

```bash
# 1. Static Gate-1 audit on a candidate bundle
uv run ragents-rsi bundle check bundles/baseline.toml

# 2. Run benchmark suite against a ragents-apiserver
RAGENTS_AUTH_TOKEN=... uv run ragents-rsi eval run \
  --server http://127.0.0.1:18088 \
  --suite benchmarks/smoke-python/benchmark.toml \
  --bundle bundles/baseline.toml \
  --concurrency 2

# 3. Inspect runs and failure clusters
uv run ragents-rsi trace list
uv run ragents-rsi trace failures <eval_run_id>
uv run ragents-rsi trace show <task_run_id> --items

# 4. Compare candidate run against baseline with 4-gate check
uv run ragents-rsi eval compare --candidate <cand_eval_id> --baseline <base_eval_id>

# 5. Start Level-2 DaemonInterceptor webhook
uv run ragents-rsi webhook serve --listen 127.0.0.1:8787
```

## Development

```bash
uv run ruff check src tests
uv run pytest
```
