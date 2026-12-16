"""Keep regressions in domain suites and exercise behavior through runtime APIs."""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from textwrap import dedent

import pytest

TESTS = Path(__file__).parent
MAX_TEST_FILES = 70
TICKET_PREFIXES = ("test_contract_", "test_ticket_")

# Match individual calls so adding a read to a reviewed test still fails.
REVIEWED_READS = {
    # Release workflow policy is defined by the checked-in YAML.
    ("test_release_workflow.py", "_workflow_text", "WORKFLOW.read_text(encoding='utf-8')"),
    # Inspect the shipped bundle for deployment-specific URLs.
    ("test_routes.py", "test_committed_web_bundle_has_no_private_companion_url",
     "path.read_text(encoding='utf-8', errors='ignore')"),
    # Inspect the icon assets and cache-busting links that browsers receive.
    ("test_routes.py", "test_the_ico_really_carries_more_than_one_size",
     "(FRONTEND.parent / 'public' / 'favicon.ico').read_bytes()"),
    ("test_routes.py", "test_the_svg_carries_explicit_dimensions",
     "(FRONTEND.parent / 'public' / 'favicon.svg').read_text(encoding='utf-8')"),
    ("test_routes.py", "test_the_icon_links_carry_a_version",
     "(FRONTEND.parent / 'index.html').read_text(encoding='utf-8')"),
    ("test_routes.py", "test_every_icon_a_browser_asks_for_is_served",
     "(FRONTEND.parent / 'index.html').read_text(encoding='utf-8')"),
}

_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
_TEMP_FIXTURES = {"tmp_path", "tmp_path_factory", "tmpdir", "tmpdir_factory", "vg_home"}
_SOURCE_DIRS = {"vecgrep", "scripts", ".github", "docs"}
_SOURCE_SUFFIXES = {".py", ".sh", ".js", ".mjs", ".ts", ".tsx", ".svelte", ".css",
                    ".html", ".toml", ".yaml", ".yml"}
_REPO_FILES = {"README.md", "AGENTS.md", "CHANGELOG.md", "CONTRIBUTING.md", ".cc-land.json"}
_FILE_READERS = {"read_text", "read_bytes", "open"}
_INSPECT_READERS = {"getsource", "getsourcelines", "findsource"}
_PATH_CALLS = {"Path", "PurePath", "str", "sorted", "list", "tuple", "next",
               "join", "joinpath", "dirname", "abspath", "with_name", "with_suffix",
               "resolve", "absolute", "glob", "rglob", "iterdir", "mktemp"}


def _test_files() -> list[Path]:
    return sorted(TESTS.rglob("test_*.py"))


def test_no_ticket_or_contract_test_files() -> None:
    offenders = [path.relative_to(TESTS) for path in _test_files()
                 if path.name.startswith(TICKET_PREFIXES)]
    assert not offenders, f"Extend the matching domain suite instead of adding {offenders}."


def test_test_file_count_stays_within_budget() -> None:
    count = len(_test_files())
    assert count <= MAX_TEST_FILES, f"{count} test files exceed the cap of {MAX_TEST_FILES}."


def _scope_nodes(scope: ast.AST) -> Iterator[ast.AST]:
    for node in ast.iter_child_nodes(scope):
        yield node
        if not isinstance(node, _SCOPES):
            yield from _scope_nodes(node)


def _bindings(nodes: list[ast.AST]) -> dict[str, list[ast.expr]]:
    bound: dict[str, list[ast.expr]] = {}

    def bind(target: ast.expr, value: ast.expr) -> None:
        if isinstance(target, ast.Name):
            bound.setdefault(target.id, []).append(value)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for item in target.elts:
                bind(item, value)

    for node in nodes:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                bind(target, node.value)
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
            bind(node.target, node.value)
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            bind(node.target, node.iter)
        elif isinstance(node, ast.arg):
            bound.setdefault(node.arg, [])
    return bound


def _name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _path_origin(
    node: ast.expr, bound: dict[str, list[ast.expr]], seen: frozenset[str] = frozenset()
) -> str:
    """Trace checkout, fixture and temporary paths through local bindings."""
    def origin(part: ast.expr) -> str:
        return _path_origin(part, bound, seen)

    def combine(parts: list[ast.expr]) -> str:
        kinds = {origin(part) for part in parts}
        if "fixture" in kinds:
            return "fixture"
        if "source" in kinds:
            return "source"
        return ""

    if isinstance(node, ast.Name):
        if node.id == "__file__":
            return "source"
        if node.id in seen:
            return ""
        values = bound.get(node.id, [])
        if not values:
            return "fixture" if node.id in _TEMP_FIXTURES else ""
        origins = {_path_origin(value, bound, seen | {node.id}) for value in values}
        return "source" if "source" in origins else "fixture" if origins == {"fixture"} else ""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        path = Path(node.value)
        if "fixtures" in path.parts and ".." not in path.parts:
            return "fixture"
        if (_SOURCE_DIRS.intersection(path.parts) or path.suffix in _SOURCE_SUFFIXES
                or path.name in _REPO_FILES):
            return "source"
    if isinstance(node, ast.Attribute) and node.attr in {"parent", "parents", "__file__"}:
        return "source" if node.attr == "__file__" else origin(node.value)
    if isinstance(node, ast.Subscript):
        return origin(node.value)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.Add)):
        return combine([node.left, node.right])
    if isinstance(node, ast.JoinedStr):
        return combine(node.values)
    if isinstance(node, ast.FormattedValue):
        return origin(node.value)
    if isinstance(node, ast.Call):
        name = _name(node.func)
        if name == "cwd":
            return "source"
        if name in _PATH_CALLS:
            receiver = [node.func.value] if isinstance(node.func, ast.Attribute) else []
            return combine(receiver + node.args)
    return ""


def _source_reads(source: str, filename: str) -> list[tuple[str, str, int]]:
    tree = ast.parse(source, filename=filename)
    inspected = _INSPECT_READERS | {
        alias.asname for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "inspect"
        for alias in node.names if alias.name in _INSPECT_READERS and alias.asname
    }
    reads: list[tuple[str, str, int]] = []

    def scan(scope: ast.AST, inherited: dict[str, list[ast.expr]], name: str) -> None:
        nodes = list(_scope_nodes(scope))
        bound = inherited | _bindings(nodes)
        for node in nodes:
            if isinstance(node, _SCOPES):
                scan(node, bound, getattr(node, "name", name))
            if isinstance(node, ast.Call) and _reads_source(node, bound, inspected):
                reads.append((name, ast.unparse(node), node.lineno))

    scan(tree, {}, "<module>")
    return reads


def _reads_source(
    call: ast.Call, bound: dict[str, list[ast.expr]], inspected: set[str]
) -> bool:
    reader = _name(call.func)
    if reader in inspected:
        return True
    if reader not in _FILE_READERS:
        return False

    receiver = call.func.value if isinstance(call.func, ast.Attribute) else None
    path_method = receiver is not None and _name(receiver) not in {"io", "os", "builtins"}
    if reader == "open":
        mode_index = 0 if path_method else 1
        modes = call.args[mode_index:mode_index + 1] or [
            kw.value for kw in call.keywords if kw.arg == "mode"
        ]
        if any(isinstance(mode, ast.Constant) and isinstance(mode.value, str)
               and set(mode.value) & set("wax") and "+" not in mode.value for mode in modes):
            return False
    paths = [receiver] if path_method and receiver is not None else []
    if call.args and (not path_method or reader != "open"):
        paths.append(call.args[0])
    paths.extend(kw.value for kw in call.keywords if kw.arg in {"path", "file", "filename"})
    return any(_path_origin(path, bound) == "source" for path in paths)


def test_no_new_source_reads() -> None:
    remaining = Counter(REVIEWED_READS)
    offenders = []
    for path in sorted(TESTS.rglob("*.py")):
        rel = path.relative_to(TESTS)
        if path == Path(__file__) or "fixtures" in rel.parts[:-1]:
            continue
        for scope, call, line in _source_reads(path.read_text(encoding="utf-8"), str(rel)):
            key = (rel.as_posix(), scope, call)
            if remaining[key]:
                remaining[key] -= 1
            else:
                offenders.append(f"{rel}:{line} {call}")

    assert not offenders, "Test behavior through an API instead of reading source:\n" + "\n".join(offenders)
    assert not +remaining, f"Remove unused source-read allowances: {list(+remaining)}"


@pytest.mark.parametrize("snippet", [
    "src = Path(__file__).parents[1] / 'vecgrep' / 'backend'\nsrc.joinpath(name).read_text()",
    "Path('vecgrep/backend/service.py').read_bytes()",
    "open(file='vecgrep/backend/service.py', mode='rb').read()",
    "inspect.getsource(service.search)",
    "from inspect import getsource as source\nsource(service.search)",
    "src = tmp_path / 'output.py'\nsrc = Path('vecgrep/backend/service.py')\nsrc.read_text()",
    "for code in Path('vecgrep').rglob('*.py'):\n    code.read_text()",
])
def test_source_read_guard_rejects_checkout_reads(snippet: str) -> None:
    assert len(_source_reads(snippet, "test_example.py")) == 1


def test_source_read_guard_allows_fixtures_and_generated_files() -> None:
    snippet = dedent("""
        FIXTURES = Path(__file__).parent / 'fixtures'

        def test_example(tmp_path):
            fixture = FIXTURES / 'example.py'
            out = tmp_path / 'generated.py'
            out.write_text(fixture.read_text())
            assert out.read_bytes() == fixture.read_bytes()
            with open(out, 'r') as handle:
                assert handle.read()
    """)
    assert _source_reads(snippet, "test_example.py") == []
