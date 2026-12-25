# `ragents-rsi`

External Recursive Self-Improvement (RSI) evaluation runner, trace diagnoser, Pareto frontier archive, non-compensatory promotion gates, Level-2 `DaemonInterceptor` webhook, and `Propose–Probe–Compose` improvement loop for [`ragents`](../ragents/README.md).

## Architecture & Capabilities

- **Harness Bundle (`src/ragents_rsi/bundle.py`)**: Content-addressed `hb_<sha256>` candidate manifests (`model`, `system_prompt`, `scheduling` + `tolerations`, immutable `permissions` with `deny_on_ask = true`, `SessionExtensionOverride` `extensions`, node-level extension/interceptor overrides & `local_dev_extensions`, `agents_md`, `skills`, `interceptor_overrides`), Gate-1 static safety checks, and safety-preserving `apply_mutation()`.
- **Parallel Eval Runner (`src/ragents_rsi/eval_runner.py`)**: Async evaluation over `ragents-apiserver` HTTP + SSE (`/api/v1/sessions`, `/api/v1/watch`, `/api/v1/sessions/{id}/context`), with automatic target-node `PATCH /api/v1/nodes/{id}` extension/interceptor sync by `node_selector` and timeout / token-budget early abort (`PATCH /api/v1/activations/{id}` `mut_spec.desired_phase = "cancelled"`).
- **External Verifier (`src/ragents_rsi/grader.py`)**: Deterministic subprocess/regex/JSON-score grading outside the agent sandbox (`RAGENTS_API_KEY` and `RAGENTS_AUTH_TOKEN` stripped).
- **Trace Archive & DEV-Only Diagnoser (`src/ragents_rsi/trace_store.py`, `diagnoser.py`)**: SQLite WAL storage of `EvalRunSummary`, `RunTrace`, full events, effective items, campaigns, and DEV-split-only failure/bottleneck trajectory diagnosis (`holdout` stays strictly blind).
- **Pareto Frontier & Four Non-Compensatory Gates (`src/ragents_rsi/pareto.py`, `gates.py`)**: Safety (`gate1_safety`), Integrity (`gate2_integrity`), Dev Capability & Pareto (`gate3_capability_pareto`), Holdout Generalization (`gate4_holdout`), and complementary frontier pairing.
- **Level-2 `DaemonInterceptor` Webhook (`src/ragents_rsi/webhook.py`)**: Stateless HTTP/UDS webhook implementing `ControlHookInvocation` -> `ControlHookResult` (`before_model_request`, `after_model_response`, `evaluate_permission`), routing directly via `session_labels["rsi.harness_id"]` across all three hooks with live `/routes/upsert` registration and `strip_markdown_fences` post-processing.
- **Automated `ImproverLoop` (`src/ragents_rsi/proposer.py`, `improver.py`)**: Closed-loop `Propose–Probe–Compose` optimization supporting `heuristic`, tool-free `llm-session` (outer Meta-Agent Session via `ragents-apiserver`), and `hybrid` proposers.

## Usage

```bash
# 1. Static Gate-1 audit on a candidate bundle
uv run ragents-rsi bundle check bundles/baseline.toml

# 2. Run benchmark suite against a ragents-apiserver
RAGENTS_AUTH_TOKEN=... uv run ragents-rsi eval run \
  --server https://ragents-api.ip.rikaaa0928.moe \
  --suite benchmarks/structured-reasoning-v1/benchmark.toml \
  --bundle bundles/exp-1-parallel.toml \
  --concurrency 2

# 3. Inspect runs, failure clusters, and DEV-only diagnosis
uv run ragents-rsi trace list
uv run ragents-rsi trace failures <eval_run_id>
uv run ragents-rsi trace diagnose <eval_run_id> --suite benchmarks/structured-reasoning-v1/benchmark.toml
uv run ragents-rsi trace show <task_run_id> --items

# 4. Run automated Phase 2 Propose-Probe-Compose improvement campaign
RAGENTS_AUTH_TOKEN=... uv run ragents-rsi improve run \
  --suite benchmarks/structured-reasoning-v1/benchmark.toml \
  --bundle bundles/exp-1-parallel.toml \
  --proposer hybrid \
  --improver-model gemini-4-hydrogen \
  --iterations 2 \
  --candidates-per-iter 2 \
  --out-bundle .rsi-data/best-bundle.toml

# 5. Inspect campaigns and compare runs
uv run ragents-rsi campaign list
uv run ragents-rsi eval compare --candidate <cand_eval_id> --baseline <base_eval_id>

# 6. Start Level-2 DaemonInterceptor webhook (TCP or UDS)
uv run ragents-rsi webhook serve --host 127.0.0.1 --port 8787
# or: uv run ragents-rsi webhook serve --uds ~/.config/ragents-daemon/exp-1/rsi-webhook.sock
```

## Development

```bash
uv run ruff check src tests
uv run pytest -v
```
