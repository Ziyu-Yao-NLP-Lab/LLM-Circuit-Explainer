import json
from pathlib import Path


def _resolve_sandbox_path(raw_path: str, sandbox_dir: Path) -> Path:
    """Resolve a tool path, allowing access only under the tools directory.

    The agent sees a single flat tools directory and refers to it as
    "sandbox_codes" (per the prompt) or "."; it addresses files inside by name.
    A leading "sandbox_codes" maps to that directory's root.
    """
    root = sandbox_dir.resolve()
    path = Path(raw_path)
    if path.is_absolute():
        candidate = path
    else:
        parts = list(path.parts)
        if parts and parts[0] == "sandbox_codes":
            parts = parts[1:]
        candidate = sandbox_dir.joinpath(*parts) if parts else sandbox_dir

    resolved = candidate.resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        raise ValueError(f"path is outside the allowed sandbox directory: {raw_path}")
    return resolved


TOOLS = [
    {
        "type": "function",
        "name": "list_directory",
        "description": "List files in the analysis tools directory.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute or relative directory path"}
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "read_file",
        "description": "Read a file in the analysis tools directory.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute or relative file path"}
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "execute_python",
        "description": (
            "Execute Python code in the pre-configured analysis environment. "
            "`model`, `tokenize`, `decode`, `components`, and `task_examples` are "
            "already in scope, along with torch, numpy, and the observation/validation "
            "primitives. Read `observation_tools.py` or `validation_tools.py` first to "
            "learn available helper function signatures before using them. "
            "Your code must assign its final output to a variable named `result`."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Complete Python code to execute"}
            },
            "required": ["code"],
            "additionalProperties": False,
        },
    },
]


def _tool_list_directory(args: dict, sandbox_dir: Path) -> str:
    try:
        path = _resolve_sandbox_path(args["path"], sandbox_dir)
    except ValueError as exc:
        return f"ERROR: {exc}"
    if not path.exists():
        return f"ERROR: path does not exist: {args['path']}"
    if not path.is_dir():
        return f"ERROR: path is a file, not a directory: {args['path']}"
    return json.dumps([f.name for f in path.iterdir()])


def _tool_read_file(args: dict, sandbox_dir: Path) -> str:
    try:
        path = _resolve_sandbox_path(args["path"], sandbox_dir)
    except ValueError as exc:
        return f"ERROR: {exc}"
    if not path.exists():
        return f"ERROR: file not found: {args['path']}"
    if path.is_dir():
        return f"ERROR: path is a directory, not a file: {args['path']}"
    return path.read_text(encoding="utf-8")


def _tool_execute_python(args: dict, sandbox) -> str:
    code = args.get("code")
    if not code:
        return "ERROR: no code provided in execute_python call"
    res = sandbox.execute(code)
    if res["success"]:
        return res["result"]
    return f"ERROR:\n{res['error']}"


def make_tool_executor(sandbox, sandbox_dir: Path):
    """Return a tool dispatcher bound to a Sandbox and its track's tools directory.

    The returned callable matches the signature call_llm_agentic expects:
        executor(tool_name: str, args: dict) -> str
    """
    def executor(tool_name: str, args: dict) -> str:
        if tool_name == "list_directory":
            return _tool_list_directory(args, sandbox_dir)
        if tool_name == "read_file":
            return _tool_read_file(args, sandbox_dir)
        if tool_name == "execute_python":
            return _tool_execute_python(args, sandbox)
        return f"ERROR: unknown tool '{tool_name}'"
    return executor
