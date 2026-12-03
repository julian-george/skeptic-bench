"""Static check that a harness can't reach hidden case data (via frames, files or modules) or tamper with the game."""

import ast
import functools
import importlib
import inspect
from pathlib import Path

ALLOWED_IMPORTS = {
    "asyncio", "collections", "dataclasses", "functools", "itertools", "json", "math", "random", "re",
    "statistics", "textwrap", "typing",
}  # fmt: skip
BANNED_NAMES = {
    "breakpoint", "compile", "delattr", "eval", "exec", "getattr", "globals", "input", "locals", "open",
    "setattr", "vars",
}  # fmt: skip
# Frame, task and format-string routes back to the caller's locals, where the hidden case lives.
BANNED_ATTRIBUTES = {
    "all_tasks", "current_task", "f_back", "f_globals", "f_locals", "format", "format_map", "get_coro",
    "get_stack", "gi_frame", "cr_frame", "ag_frame", "print_stack", "tb_frame",
}  # fmt: skip


def _import_violations(tree: ast.Module, llm_module: object) -> tuple[dict[str, object], list[str]]:
    modules: dict[str, object] = {}
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in ALLOWED_IMPORTS:
                    modules[alias.asname or alias.name] = importlib.import_module(alias.name)
                else:
                    violations.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            names = [(alias.name, alias.asname) for alias in node.names]
            if node.level == 0 and node.module == "skeptic_bench" and names == [("llm", None)]:
                modules["llm"] = llm_module
            elif node.level == 0 and node.module in ALLOWED_IMPORTS:
                module = importlib.import_module(node.module)
                for name, _ in names:
                    value = getattr(module, name, None)
                    if name == "*" or name.startswith("_") or name in BANNED_ATTRIBUTES or inspect.ismodule(value):
                        violations.append(f"from {node.module} import {name}")
            else:
                violations.append(f"from {'.' * node.level}{node.module or ''} import ...")
    return modules, violations


@functools.cache
def harness_violations(path: Path, llm_names: frozenset[str]) -> tuple[str, ...]:
    """Problems in the harness source; llm_names are the only llm attributes it may read."""
    from skeptic_bench import llm

    tree = ast.parse(path.read_text(), str(path))
    modules, violations = _import_violations(tree, llm)
    attribute_bases = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id in BANNED_NAMES or node.id.startswith("__"):
                violations.append(f"use of {node.id}")
            elif node.id in modules and id(node) not in attribute_bases:
                violations.append(f"bare reference to module {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in BANNED_ATTRIBUTES:
                hint = " (use an f-string)" if node.attr in ("format", "format_map") else ""
                violations.append(f"attribute .{node.attr}{hint}")
            elif isinstance(node.value, ast.Name) and node.value.id in modules:
                module = modules[node.value.id]
                if not isinstance(node.ctx, ast.Load):
                    violations.append(f"assigning {node.value.id}.{node.attr}")
                elif module is llm and node.attr not in llm_names:
                    violations.append(f"llm.{node.attr} (allowed: {', '.join(sorted(llm_names))})")
                elif inspect.ismodule(getattr(module, node.attr, None)):
                    violations.append(f"module {node.value.id}.{node.attr}")
    return tuple(violations)
