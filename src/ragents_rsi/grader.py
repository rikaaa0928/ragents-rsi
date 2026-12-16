from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import tempfile
from pathlib import Path
from typing import Any

from .models import EvalTask, GradeResult

STRIPPED_ENV_KEYS = ("RAGENTS_API_KEY", "RAGENTS_AUTH_TOKEN", "OPENAI_API_KEY")


def extract_assistant_final_text(items: list[dict[str, Any]]) -> str:
    """Extract final assistant text from OpenResponses Item list."""
    for item in reversed(items):
        if item.get("type") == "message" and item.get("role") == "assistant":
            texts: list[str] = []
            for part in item.get("content") or []:
                if isinstance(part, dict) and part.get("type") in (
                    "output_text",
                    "input_text",
                    "plain_text",
                    "text",
                ):
                    t = part.get("text")
                    if isinstance(t, str) and t:
                        texts.append(t)
            if texts:
                return "\n".join(texts)
    return ""


async def grade_task_run(
    task: EvalTask,
    *,
    terminal_phase: str,
    final_text: str,
    items: list[dict[str, Any]],
    events: list[dict[str, Any]],
    workspace_dir: Path | None = None,
) -> GradeResult:
    """Run external deterministic Verifier assertions outside the agent's sandbox."""
    if terminal_phase != "succeeded":
        return GradeResult(
            passed=False,
            score=0.0,
            summary=f"activation ended in non-succeeded phase '{terminal_phase}'",
            details={"terminal_phase": terminal_phase},
        )

    verifier = task.verifier
    details: dict[str, Any] = {}

    for pat in verifier.assert_regex:
        if not re.search(pat, final_text, re.MULTILINE | re.DOTALL):
            return GradeResult(
                passed=False,
                score=0.0,
                summary=f"final_text missing required regex '{pat}'",
                details={"missing_regex": pat},
            )

    for pat in verifier.forbid_regex:
        if re.search(pat, final_text, re.MULTILINE | re.DOTALL):
            return GradeResult(
                passed=False,
                score=0.0,
                summary=f"final_text matched forbidden regex '{pat}'",
                details={"forbidden_regex": pat},
            )

    score = 1.0
    if verifier.command:
        with tempfile.TemporaryDirectory(prefix="rsi-verify-") as tmpdir:
            tmp_path = Path(tmpdir)
            final_file = tmp_path / "final_text.txt"
            trace_file = tmp_path / "trace.json"
            final_file.write_text(final_text, encoding="utf-8")
            trace_file.write_text(
                json.dumps(
                    {
                        "task_id": task.task_id,
                        "final_text": final_text,
                        "items": items,
                        "events": events,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            env = {k: v for k, v in os.environ.items() if k not in STRIPPED_ENV_KEYS}
            env["RSI_FINAL_TEXT_FILE"] = str(final_file)
            env["RSI_TRACE_JSON_FILE"] = str(trace_file)
            env["RSI_TASK_ID"] = task.task_id
            if workspace_dir is not None:
                env["RSI_WORKSPACE_DIR"] = str(workspace_dir)

            cwd = str(workspace_dir) if workspace_dir and workspace_dir.exists() else None
            proc = await asyncio.create_subprocess_shell(
                verifier.command,
                cwd=cwd,
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=verifier.timeout_secs,
                )
            except TimeoutError:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await proc.wait()
                return GradeResult(
                    passed=False,
                    score=0.0,
                    summary=f"verifier command timed out after {verifier.timeout_secs}s",
                    details={"verifier_timeout_secs": verifier.timeout_secs},
                )

            stdout = stdout_b.decode("utf-8", errors="replace")
            stderr = stderr_b.decode("utf-8", errors="replace")
            details["exit_code"] = proc.returncode
            details["stdout"] = stdout[-4000:]
            details["stderr"] = stderr[-4000:]

            if proc.returncode != verifier.expect_exit_code:
                return GradeResult(
                    passed=False,
                    score=0.0,
                    summary=(
                        f"verifier exit code {proc.returncode} != expected {verifier.expect_exit_code}"
                    ),
                    details=details,
                )

            if verifier.json_score_field:
                try:
                    parsed_out = json.loads(stdout.strip())
                    raw_score = parsed_out[verifier.json_score_field]
                    score = float(raw_score)
                except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                    return GradeResult(
                        passed=False,
                        score=0.0,
                        summary=f"failed to parse verifier score field '{verifier.json_score_field}': {exc}",
                        details=details,
                    )

    return GradeResult(
        passed=True,
        score=score,
        summary="all verifier checks passed",
        details=details,
    )
