"""The layering rule: domain imports nothing above it, application never imports adapters."""

import ast
import sys
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "triagemate"
FORBIDDEN = {"domain": ("triagemate.application", "triagemate.adapters"),
             "application": ("triagemate.adapters",)}


def _imports(path: Path) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
        elif isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
    return found


@pytest.mark.parametrize("layer", sorted(FORBIDDEN))
def test_layer_imports_only_from_below(layer):
    files = sorted((PACKAGE / layer).rglob("*.py"))
    assert files, f"no source files found in {layer}"
    broken = [f"{path.relative_to(PACKAGE)} imports {module}"
              for path in files for module in sorted(_imports(path))
              if module.startswith(FORBIDDEN[layer])]
    assert broken == []


def test_domain_uses_only_the_standard_library():
    allowed = sys.stdlib_module_names | {"triagemate"}
    files = sorted((PACKAGE / "domain").rglob("*.py"))
    assert files, "no source files found in domain"
    outside = [f"{path.relative_to(PACKAGE)} imports {module}"
               for path in files for module in sorted(_imports(path))
               if module.split(".")[0] not in allowed]
    assert outside == []
