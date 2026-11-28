"""Static and runtime checks of the layer rules.

    model       -> (nothing in the package)
    trajectory  -> (nothing in the package)
    solvers     -> model, trajectory
    evaluation  -> model, trajectory
    runrecord   -> trajectory

The package root (``coulomb_flow/__init__.py``) must import nothing, so it
is allowed everywhere.  Checks cover direct imports and the transitive
closure inside the package.
"""

from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys
import unittest

SRC = Path(__file__).resolve().parents[1] / "src"
PACKAGE = SRC / "coulomb_flow"

ALLOWED = {
    "root": set(),
    "model": {"model"},
    "trajectory": {"trajectory"},
    "solvers": {"solvers", "model", "trajectory"},
    "evaluation": {"evaluation", "model", "trajectory"},
    "runrecord": {"runrecord", "trajectory"},
}


def module_name(path: Path) -> str:
    parts = list(path.relative_to(SRC).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def layer(module: str) -> str:
    parts = module.split(".")
    return "root" if len(parts) == 1 else parts[1]


def package_imports(path: Path) -> set[str]:
    """Absolute names of ``coulomb_flow`` modules imported by ``path``."""
    module = module_name(path)
    is_package = path.name == "__init__.py"
    base = module.split(".") if is_package else module.split(".")[:-1]
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names if a.name.split(".")[0] == "coulomb_flow"}
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                anchor = base[: len(base) - (node.level - 1)]
                target = ".".join(anchor + ([node.module] if node.module else []))
            else:
                target = node.module or ""
            if target.split(".")[0] != "coulomb_flow":
                continue
            found.add(target)
            for alias in node.names:  # "from . import trajectory" imports a module
                candidate = f"{target}.{alias.name}"
                if (SRC / Path(*candidate.split("."))).with_suffix(".py").exists() or (
                    SRC / Path(*candidate.split(".")) / "__init__.py"
                ).exists():
                    found.add(candidate)
    return found


def import_graph() -> dict[str, set[str]]:
    return {module_name(p): package_imports(p) for p in PACKAGE.rglob("*.py")}


class ImportRuleTests(unittest.TestCase):
    def test_direct_imports_respect_layers(self) -> None:
        violations = []
        for module, imports in import_graph().items():
            for target in imports:
                if layer(target) == "root":
                    continue
                if layer(target) not in ALLOWED[layer(module)]:
                    violations.append(f"{module} -> {target}")
        self.assertEqual(violations, [])

    def test_transitive_imports_respect_layers(self) -> None:
        graph = import_graph()

        def closure(start: str) -> set[str]:
            seen, stack = set(), [start]
            while stack:
                for target in graph.get(stack.pop(), ()):
                    # importing a.b.c also executes a.b's __init__
                    parts = target.split(".")
                    for k in range(2, len(parts) + 1):
                        name = ".".join(parts[:k])
                        if name not in seen:
                            seen.add(name)
                            stack.append(name)
            return seen

        violations = []
        for module in graph:
            for target in closure(module):
                if layer(target) != "root" and layer(target) not in ALLOWED[layer(module)]:
                    violations.append(f"{module} ~> {target}")
        self.assertEqual(violations, [])

    def test_package_root_imports_nothing(self) -> None:
        self.assertEqual(package_imports(PACKAGE / "__init__.py"), set())

    def test_importing_evaluation_loads_no_solver(self) -> None:
        code = (
            "import sys; sys.path.insert(0, %r);"
            "import coulomb_flow.evaluation.fluctuations, coulomb_flow.evaluation.convergence,"
            " coulomb_flow.evaluation.statistics, coulomb_flow.runrecord;"
            "print(','.join(m for m in sys.modules if m.startswith('coulomb_flow.solvers')))"
        ) % str(SRC)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.strip(), "")


if __name__ == "__main__":
    unittest.main()
