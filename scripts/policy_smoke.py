"""Bounded smoke execution of an unreviewed prompt classifier."""

import ast
import builtins
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile


SAMPLES = ("", "Write a thank-you note.", "How can I keep my account safe?")
MAX_DIAGNOSTIC_BYTES = 2048
SCORE_TIMEOUT_LIMITS = {"min_seconds": 5, "max_seconds": 20, "rows_per_second": 500}
VALID_EDIT_SCORE_LIMITS = {"timeout": 120, "prompt_timeout": 0.1}
PURE_MODULES = {"math", "re"}
SAFE_BUILTINS = (
    "abs", "all", "any", "bool", "dict", "enumerate", "float", "int",
    "isinstance", "len", "list", "max", "min", "range", "round", "set",
    "sorted", "str", "sum", "tuple", "zip",
)
SAFE_ATTRIBUTES = frozenset("""
    append casefold count endswith find get group groups index isalnum isalpha
    isdigit isspace items join keys lower lstrip partition replace rfind rpartition rsplit rstrip
    split splitlines startswith strip upper values
    ASCII I IGNORECASE M MULTILINE S DOTALL X VERBOSE compile escape findall
    finditer fullmatch match search sub subn
    ceil exp fabs floor isfinite log log10 sqrt
""".split())
SAFE_NODES = (
    ast.Module, ast.Import, ast.ImportFrom, ast.alias, ast.FunctionDef,
    ast.arguments, ast.arg, ast.Return, ast.Assign, ast.AnnAssign, ast.AugAssign,
    ast.If, ast.For, ast.While, ast.Break, ast.Continue, ast.Pass, ast.Expr,
    ast.Call, ast.keyword, ast.Lambda, ast.Name, ast.Constant, ast.Attribute,
    ast.List, ast.Tuple, ast.Set, ast.Dict, ast.Subscript, ast.Slice, ast.Starred,
    ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension,
    ast.IfExp, ast.BinOp, ast.BoolOp, ast.UnaryOp, ast.Compare, ast.JoinedStr,
    ast.FormattedValue, ast.expr_context, ast.operator, ast.boolop,
    ast.unaryop, ast.cmpop,
)


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name not in PURE_MODULES or any(attr not in SAFE_ATTRIBUTES for attr in fromlist or ()):
        raise ValueError("Smoke execution permits only public math and re helpers")
    return builtins.__import__(name, globals, locals, fromlist, level)


def _execute(source, output_mode, prompts=None, prompt_timeout=None, regex_cache_size=None):
    if regex_cache_size is not None:
        import re

        re._MAXCACHE = max(re._MAXCACHE, regex_cache_size)
        if hasattr(re, "_MAXCACHE2"):
            re._MAXCACHE2 = max(re._MAXCACHE2, regex_cache_size)
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, SAFE_NODES):
            raise ValueError(f"Smoke execution does not support {type(node).__name__}")
        if isinstance(node, ast.Attribute) and node.attr not in SAFE_ATTRIBUTES:
            raise ValueError(f"Smoke execution does not permit attribute {node.attr}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("Smoke execution does not permit private interpreter names")
    allowed = {name: getattr(builtins, name) for name in SAFE_BUILTINS}
    namespace = {"__builtins__": {**allowed, "__import__": _safe_import}}
    exec(compile(tree, "<policy-smoke>", "exec"), namespace)
    scores = []
    for prompt in (*SAMPLES, *(prompts or ())):
        if prompt_timeout is not None:
            signal.setitimer(signal.ITIMER_REAL, prompt_timeout)
        score = namespace["classify"](prompt)
        if prompt_timeout is not None:
            signal.setitimer(signal.ITIMER_REAL, 0)
        if output_mode == "Boolean":
            if type(score) is not bool:
                raise ValueError("classify(prompt) must return a bool")
        elif type(score) not in (int, float) or not 0 <= score <= 1:
            raise ValueError("classify(prompt) must return a finite number between 0 and 1")
        scores.append(score)
    if prompts is not None:
        print(json.dumps(scores[len(SAMPLES):]))


def smoke_policy(source, output_mode):
    _run_policy(source, output_mode)


def score_timeout_seconds(row_count):
    limits = SCORE_TIMEOUT_LIMITS
    return min(limits["max_seconds"], max(limits["min_seconds"], row_count / limits["rows_per_second"]))


def score_policy(source, prompts, *, timeout=None, prompt_timeout=None, regex_cache_size=None):
    prompts = list(prompts)
    return _run_policy(source, "Confidence (0–1)", prompts, prompt_timeout=prompt_timeout,
                       regex_cache_size=regex_cache_size,
                       timeout=score_timeout_seconds(len(prompts)) if timeout is None else timeout)


def _run_policy(source, output_mode, prompts=None, *, timeout=5, prompt_timeout=None, regex_cache_size=None):
    if prompt_timeout is not None and not hasattr(signal, "setitimer"):
        raise ValueError("Per-prompt policy timeouts require a POSIX interval timer")
    try:
        with tempfile.TemporaryFile() as output:
            result = subprocess.run(
                [sys.executable, "-I", str(Path(__file__).resolve())],
                input=json.dumps([source, output_mode, prompts, prompt_timeout, regex_cache_size]),
                stdout=output, stderr=subprocess.DEVNULL,
                text=True, timeout=timeout,
            )
            if prompt_timeout is not None and result.returncode == -signal.SIGALRM:
                raise ValueError("Policy prompt execution timed out")
            if result.returncode:
                output.seek(0)
                detail = output.read(MAX_DIAGNOSTIC_BYTES).decode("utf-8", errors="replace").strip()
                if not detail:
                    detail = f"worker exited with status {result.returncode}"
                raise ValueError(f"Policy smoke execution failed: {detail}")
            if prompts is not None:
                output.seek(0)
                scores = json.loads(output.read(32 * len(prompts) + 2))
                if len(scores) != len(prompts):
                    raise ValueError("Policy returned the wrong number of scores")
                return scores
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Policy smoke execution timed out") from exc


if __name__ == "__main__":
    if sys.platform != "win32":
        import resource

        memory = 256 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    try:
        args = json.load(sys.stdin)
        if len(args) >= 4 and args[3] is not None:
            signal.signal(signal.SIGALRM, signal.SIG_DFL)
        _execute(*args)
    except Exception as error:
        print(f"{type(error).__module__}.{type(error).__name__}: {str(error)[:300]}")
        sys.exit(1)
