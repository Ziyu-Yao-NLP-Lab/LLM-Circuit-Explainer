from __future__ import annotations

import contextlib
import copy
import io
import pprint
import threading
import traceback
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from transformer_lens import ActivationCache, HookedTransformer

from hyve.providers.base import ModelBundle

_STDOUT_CAP = 4000


def _clean_error(tb_str: str) -> str:
    marker = "Traceback (most recent call last):"
    idx = tb_str.rfind(marker)
    if idx == -1:
        return tb_str.strip()
    tb = tb_str[idx:]
    lines = tb.splitlines()
    cleaned = [lines[0]]
    i = 1
    while i < len(lines):
        line = lines[i]
        if line.startswith("  File "):
            if '"<string>"' in line:
                cleaned.append(line)
                i += 1
                if i < len(lines) and lines[i] and not lines[i].startswith("  File ") and not lines[i][0].isalpha():
                    cleaned.append(lines[i])
                    i += 1
            else:
                i += 1
                if i < len(lines) and not lines[i].startswith("  File ") and not lines[i][0:1].isalpha():
                    i += 1
        else:
            cleaned.append(line)
            i += 1
    return "\n".join(cleaned)


def _to_jsonable(obj, _depth: int = 0):
    if _depth > 8:
        return repr(obj)
    if isinstance(obj, torch.Tensor):
        return obj.detach().float().cpu().tolist()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _to_jsonable(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v, _depth + 1) for v in obj]
    return obj


class Sandbox:
    """In-process exec sandbox bound to one loaded model.

    tools is the per-track {name: function} mapping the provider supplies
    (observation + validation primitives). model/tokenize/decode come from the
    provider's ModelBundle.
    """

    def __init__(
        self,
        bundle: ModelBundle,
        components: list[dict],
        task_examples: list[dict],
        tools: dict,
    ):
        self.model = bundle.model
        self._components = copy.deepcopy(components)
        self._task_examples = copy.deepcopy(task_examples)
        self._template = {
            "torch": torch,
            "np": np,
            "F": F,
            "HookedTransformer": HookedTransformer,
            "ActivationCache": ActivationCache,
            "Callable": Callable,
            "Optional": Optional,
            "model": bundle.model,
            "tokenize": bundle.tokenize,
            "decode": bundle.decode,
            **tools,
        }

    def execute(self, code: str, timeout: int = 300) -> dict:
        ns = dict(self._template)
        ns["components"] = copy.deepcopy(self._components)
        ns["task_examples"] = copy.deepcopy(self._task_examples)
        ns["result"] = None

        err_box: list[str] = []
        done = threading.Event()
        stdout_buf = io.StringIO()

        def _runner():
            try:
                with contextlib.redirect_stdout(stdout_buf):
                    exec(compile(code, "<string>", "exec"), ns)
            except BaseException:
                err_box.append(traceback.format_exc())
            finally:
                done.set()

        t = threading.Thread(target=_runner, daemon=True)
        try:
            t.start()
            if not done.wait(timeout=timeout):
                return {"success": False, "result": "", "error": f"TimeoutExpired after {timeout}s"}
            if err_box:
                return {"success": False, "result": "", "error": _clean_error(err_box[0])}

            result_repr = pprint.pformat(_to_jsonable(ns.get("result")), width=100, compact=True)
            stdout_text = stdout_buf.getvalue().strip()
            if len(stdout_text) > _STDOUT_CAP:
                stdout_text = stdout_text[:_STDOUT_CAP] + "\n... [stdout truncated]"
            if stdout_text:
                result_str = f"[stdout]\n{stdout_text}\n\n[result]\n{result_repr}"
            else:
                result_str = result_repr
            return {"success": True, "result": result_str, "error": ""}
        finally:
            try:
                self.model.reset_hooks()
            except Exception:
                pass
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
