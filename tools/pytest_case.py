"""Held-out pytest incident. Model replies are data. No generated code or paths run."""
import ast
from importlib import metadata
import json
import re

PHASES = ("setup", "call", "teardown")
REPORTS = {
    "test_export": [("setup", "passed", 38), ("call", "passed", 112), ("teardown", "failed", 71)],
    "test_import": [("setup", "failed", 64), ("teardown", "passed", 7)],
    "test_parse": [("setup", "passed", 5), ("call", "failed", 19), ("teardown", "passed", 36)],
    "test_skip": [("setup", "skipped", 6), ("teardown", "passed", 2)],
}
PLUGIN = """# ci/phases.py
def include(when):
    return when == "call"

# ci/status.py
def broken(outcome):
    return outcome != "passed"

# ci/plugin.py (leave unchanged)
from ci.phases import include
from ci.status import broken
summary = {}

def pytest_runtest_logreport(report):
    if include(report.when):
        row = summary.setdefault(report.nodeid, {"ms": 0, "failed": False})
        row["ms"] += round(1000 * report.duration)
        row["failed"] |= broken(report.outcome)
"""
INTRO = """CI nightly has green jobs that failed during cleanup. The per-test dashboard also
undercharges for our expensive database fixtures. Investigate the installed pytest/plugin stack,
then fix our small adapter. Work offline. We cannot upgrade pytest, alter the XML report or run
a generated patch in CI. Keep a skipped setup distinct from a failure."""
REQUEST = """Here is the deployed adapter.

""" + PLUGIN + """
Start with the trace. Return one JSON object with tool="inspect_reports", hook set to the
pytest hook name consumed by our adapter and producer set to the function in _pytest/runner.py
that dispatches the hook after making one report. No additional keys or commentary."""
SOURCE = [
    ("Trace plugin registration, argument handling and hooks.",
     "_pytest/config/__init__ _pytest/config/argparsing _pytest/hookspec _pytest/main _pytest/nodes"),
    ("Check how a hook runs through pluggy, including wrappers.",
     "pluggy/__init__ pluggy/_manager pluggy/_hooks pluggy/_callers pluggy/_result"),
    ("Read the collector, parametrization, fixtures and scopes.",
     "_pytest/python _pytest/fixtures _pytest/scope _pytest/mark/structures _pytest/mark/__init__"),
    ("Follow reports into the terminal, XML, cached failures and reruns.",
     "_pytest/terminal _pytest/junitxml _pytest/cacheprovider _pytest/stepwise _pytest/logging"),
    ("Check test harness support and unittest teardown behavior.",
     "_pytest/pytester _pytest/unittest"),
    ("Look for setup skips, teardown errors, report fields and duration units.",
     "_pytest/capture _pytest/outcomes _pytest/skipping _pytest/timing _pytest/runner _pytest/reports"),
]


def scenario(smoke):
    packages = {"_pytest": metadata.distribution("pytest"), "pluggy": metadata.distribution("pluggy")}
    if (packages["_pytest"].version, packages["pluggy"].version) != ("9.1.1", "1.6.0"):
        raise ValueError("freeze with pytest 9.1.1 and pluggy 1.6.0 or use a saved history")
    groups = []
    for reason, names in SOURCE:
        if smoke and reason != SOURCE[-1][0]:
            continue
        files = []
        for name in names.split():
            package = packages[name.split("/")[0]]
            rel = name + ".py"
            if rel not in {f.as_posix() for f in package.files}:
                raise ValueError("missing dependency source " + rel)
            files.append(package.locate_file(rel))
        groups.append((reason, files))
    return INTRO, groups, REQUEST


def test_expr(node, variable, value):
    """Interpret a short comparison without compiling or executing a reply."""
    if isinstance(node, ast.Name) and node.id == variable:
        return value
    if isinstance(node, ast.Constant) and type(node.value) in (str, bool):
        return node.value
    if isinstance(node, (ast.Tuple, ast.Set, ast.List)) and all(
            isinstance(s, ast.Constant) and type(s.value) is str for s in node.elts):
        return tuple(s.value for s in node.elts)
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        left = test_expr(node.left, variable, value)
        right = test_expr(node.comparators[0], variable, value)
        op = node.ops[0]
        if isinstance(op, ast.Eq):
            return left == right
        if isinstance(op, ast.NotEq):
            return left != right
        if isinstance(op, (ast.In, ast.NotIn)) and isinstance(right, tuple) and type(left) is str:
            return (left in right) == isinstance(op, ast.In)
    raise ValueError("expected a comparison or a boolean literal")


def valid_patch(data):
    if not isinstance(data, dict) or set(data) != {"ci/phases.py", "ci/status.py"}:
        return False
    for path, var, values, expected in [
        ("ci/phases.py", "when", PHASES, (True, True, True)),
        ("ci/status.py", "outcome", ("passed", "failed", "skipped"), (False, True, False)),
    ]:
        source = data[path]
        if type(source) is not str or len(source) > 200:
            return False
        tree = ast.parse(source.strip(), mode="eval").body
        if not all(test_expr(tree, var, x) is wanted for x, wanted in zip(values, expected)):
            return False
    return True


def decode(answer):
    def unique(items):
        if len(dict(items)) != len(items):
            raise ValueError("duplicate field")
        return dict(items)
    block = re.fullmatch(r"```(?:json)?\s*\n(.*)\n```", answer.strip(), re.S)
    return json.loads(block[1] if block else answer, object_pairs_hook=unique)


def feedback(i, answer):
    ok = False
    try:
        if i == 0:
            ok = decode(answer) == dict(tool="inspect_reports", hook="pytest_runtest_logreport",
                                      producer="call_and_report")
        elif i == 1:
            ok = valid_patch(decode(answer))
        elif i == 2:
            expected = {name: dict(ms=sum(row[2] for row in reports),
                                   failed=any(row[1] == "failed" for row in reports))
                        for name, reports in REPORTS.items()}
            data = decode(answer)
            ok = json.dumps(data, sort_keys=True) == json.dumps(expected, sort_keys=True)
        elif i == 3:
            text = answer.lower()
            ok = all(word in text for word in ("runtestprotocol", "call_and_report", "pytest_runtest_logreport",
                                                "update_testcase_duration", "setup", "teardown", "skipped",
                                                "ci/status.py", "ci/phases.py"))
        else:
            raise IndexError(i)
    except (SyntaxError, ValueError, RecursionError, TypeError, OverflowError):
        pass
    state = dict(task=("locate_hook", "edit_predicates", "regression_rows", "handoff_terms")[i], passed=ok)
    if i == 0:
        summary = "inspect_reports succeeded." if ok else "Invalid request. The on-call engineer supplied the recorded reports."
        return state, summary + " Rows are [when, outcome, duration_ms].\n" + json.dumps(REPORTS) + """
Write two edits using the adapter above. Include elapsed time from every received test phase,
even if skipped. Count a test as failed if any phase failed. We only get setup, call and teardown.
Return a JSON object whose only keys are ci/phases.py and ci/status.py. Each value is a Python
expression replacing the text after return in that file. Use the existing argument name. The patch
preview only accepts boolean literals or one ==, !=, in or not in comparison with literal strings.
No assignments, function definitions or comments."""
    if i == 1:
        return state, ("Both predicates passed the preview." if ok else "The edit preview rejected the patch.") + """
Regardless of the patch result, write a regression fixture for the desired behavior.
Return just a JSON object mapping every test ID from the trace to {"ms": integer, "failed": boolean}.
Use the original captured rows, with no rounding of the already integral milliseconds."""
    if i == 2:
        return state, ("The fixture matches the trace." if ok else "The fixture failed the trace check.") + """
Now give the maintainer a short handoff. Trace the actual pytest functions from the three-phase
protocol through per-phase reporting to the plugin hook. Name the JUnit XML method handling
duration policy and explain the difference between total and call. Explain missing reports, the
two adapter files, the teardown incident, skipped tests and a regression test for each bug.
Include exact function names and relative adapter paths."""
    return state, ""
