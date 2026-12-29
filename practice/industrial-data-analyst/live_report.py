"""Optional local inference for the report UI. The model stays in a child process."""
import json
import os
from pathlib import Path
import subprocess
import sys

from case_replay import classify_result

BASE = Path(__file__).resolve().parent
TIMEOUT_SECONDS = 180


def _paths():
    snapshot = os.environ.get("REPORT_SNAPSHOT", "").strip()
    python = os.environ.get("REPORT_PYTHON", "").strip() or sys.executable
    if not snapshot or not python:
        return None
    try:
        # Keep the venv interpreter path even when it is a symlink.
        exe, directory = Path(python).absolute(), Path(snapshot).absolute()
        if os.name == "nt" and exe.suffix.lower() != ".exe":
            return None
        if directory.is_dir() and exe.is_file() and os.access(exe, os.X_OK):
            return exe, directory
    except (OSError, ValueError):
        pass
    return None


def configured() -> bool:
    """Check explicit local paths only. The child verifies the model revision and CUDA."""
    return _paths() is not None


def _validated(output, question):
    try:
        payload = json.loads(output)
        model, result, count = payload["model"], payload["result"], payload["executions"]
        if payload["question"] != question or type(count) is not int:
            raise ValueError
        if not isinstance(model["raw"], str) or model["stop"] not in ("eos", "length"):
            raise ValueError
        query = result["action"] == "query"
        if count != int(query):
            raise ValueError
        if query:
            if not (isinstance(result["sql"], str) and isinstance(result["params"], dict)
                    and isinstance(result["columns"], list) and isinstance(result["rows"], list)
                    and all(isinstance(row, list) for row in result["rows"])):
                raise ValueError
        elif not isinstance(result["message"], str):
            raise ValueError
        classify_result(result)
        # Internal exception details are not intended for the UI.
        result.pop("error", None)
        return payload
    except (ValueError, KeyError, TypeError, RecursionError):
        raise RuntimeError("本机推理返回的数据校验失败，请重试。") from None


def ask(question: str, *, scoped=False) -> dict:
    """Run one question offline and return the validated report_service payload."""
    if not isinstance(question, str) or not question.strip() or len(question) > 500 or "\x00" in question:
        raise ValueError("请输入 1 到 500 个有效字符。")
    paths = _paths()
    if not paths:
        raise RuntimeError("本机推理未配置，请检查模型目录和 Python 解释器。")
    python, snapshot = paths
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONIOENCODING": "utf-8"}
    try:
        proc = subprocess.run(
            [str(python), "-B", "-X", "utf8", str(BASE / ("local_report.py" if scoped else "report_service.py")),
             str(snapshot), "--", question],
            cwd=BASE, env=env, shell=False, stdin=subprocess.DEVNULL,
            capture_output=True, text=True, encoding="utf-8", timeout=TIMEOUT_SECONDS,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError("本机推理超时，请稍后重试。") from None
    except (OSError, subprocess.SubprocessError, ValueError):
        raise RuntimeError("无法运行本机推理，请检查运行环境。") from None
    if proc.returncode:
        raise RuntimeError("本机推理失败，请检查模型版本、依赖和显存。")
    if not scoped:
        return _validated(proc.stdout, question)
    try:
        payload = json.loads(proc.stdout)
        result, model = payload["result"], payload["model"]
        action, n = result["action"], payload["executions"]
        if (payload["question"] != question or type(n) is not int or n not in (0,1)
                or model["stop"] not in ("eos","skipped","length") or not isinstance(model["raw"],str)):
            raise ValueError
        if action == "query":
            if (n != 1 or not isinstance(result["sql"],str) or not isinstance(result["params"],dict)
                    or not isinstance(result["columns"],list) or not isinstance(result["rows"],list)
                    or not all(isinstance(r,list) and len(r)==len(result["columns"]) for r in result["rows"])):
                raise ValueError
        elif (action not in ("write","clarify","refuse","blocked") or
              not isinstance(result["message"],str) or (n and action!="blocked")):
            raise ValueError
        result.pop("error",None)
        return payload
    except (ValueError,KeyError,TypeError,RecursionError):
        raise RuntimeError("本机推理返回的数据校验失败，请重试。") from None
