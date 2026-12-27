"""A local pip source investigation and an isolated wheel mirror regression."""
import ast
from importlib import metadata
import json

from pytest_case import decode

INTRO = """Our offline build mirror is serving stale wheels even though pip picks a newer
release. Investigate using this read-only copy of pip. The separate adapter belongs to
our application. Keep the fix there. Don't run commands or contact an index. I'll supply
captured tool results and ask for one operation at a time."""

SOURCE = [
    ("Trace requirement parsing and the adapter to the resolver.", "_internal/req"),
    ("Follow the resolver through the candidate provider and its backtracking code.",
     "_internal/resolution _vendor/resolvelib"),
    ("Check how pip reads local metadata and locates distributions.",
     "_internal/metadata _vendor/packaging/metadata.py _vendor/packaging/direct_url.py"),
    ("Inspect wheel operations and the handling of prepared requirements.",
     "_internal/operations _internal/utils/wheel.py _internal/utils/hashes.py _internal/utils/packaging.py "
     "_internal/utils/compatibility_tags.py _internal/utils/unpacking.py _internal/utils/urls.py"),
    ("Read the vendored package name, version and specifier implementations.",
     "_vendor/packaging/utils.py _vendor/packaging/version.py _vendor/packaging/markers.py "
     "_vendor/packaging/specifiers.py _vendor/packaging/_parser.py _vendor/packaging/_tokenizer.py "
     "_vendor/packaging/tags.py _vendor/packaging/requirements.py"),
    ("Check models for links, wheels, candidates and their callers.", "_internal/models"),
    ("Find where the index applies constraints and orders installation candidates.", "_internal/index"),
]

REQUEST = """The mirror already filters platform tags, interpreter compatibility and supported
files. Here's the remaining code from our adapter, with imports in place.

mirror/keys.py
from pip._vendor.packaging.utils import canonicalize_name
def project(name):
    return name.lower()

mirror/order.py
from pip._vendor.packaging.version import Version
def rank(raw):
    return raw

First request a trace. Find the class in pip's package_finder.py which computes the
best candidate. Identify the method that filters applicable candidates and the
private comparison key method. Return only JSON with exactly these fields:
{"tool":"inspect_candidates","class":"...","filter":"...","key":"..."}"""

# All versions in this task parse. IDs represent different files in the local mirror.
ROWS = [
    ["ca", "Cloud_IO", "1.9", False], ["cb", "cloud.io", "1.12", False],
    ["cc", "Cloud-IO", "1.14", True], ["cd", "cloud_IO", "1.15rc1", False],
    ["ce", "cloud---io", "1.12.post1", False], ["cf", "cloudio", "1.90", False],
    ["dg", "db-kit", "2.9.2", False], ["dh", "DB.KIT", "2.10", False],
    ["di", "db__kit", "3.0.dev1", False], ["dj", "DB-KIT", "2.11", True],
]
PINS = {"canary": ["cloud-IO", "1.14"], "fleet": ["db_kit", "2.11"],
        "dev": ["DB.KIT", "3.0.dev1"], "legacy": ["cloud.io", "1.09"],
        "missing": ["cloudio", "1.12"]}
EXTRA = [["ck", "cloud.io", "1.14.0", False], ["dl", "db_kit", "2.11.0", False],
         ["dm", "db_kit", "2.11.0", False]]
TASKS = ("locate_candidates", "edit_mirror", "stable_matrix", "pinned_matrix", "tie_breaks", "handoff_terms")


def scenario(smoke):
    dist = metadata.distribution("pip")
    if dist.version != "26.1.2":
        raise ValueError("freeze with pip 26.1.2 or use a saved history")
    sources = {f.as_posix():f for f in dist.files if f.suffix == ".py"}
    groups = []
    for note,items in (SOURCE[-1:] if smoke else SOURCE):
        files = []
        for item in items.split():
            anchor = "pip/" + item
            matches = sorted(key for key in sources if key==anchor or key.startswith(anchor+"/"))
            if not matches:
                raise ValueError("missing source " + item)
            files.extend(dist.locate_file(sources[key]) for key in matches)
        groups.append((note,files))
    return INTRO, groups, REQUEST


def patch(data):
    """Match the requested syntax only. Never import or execute generated edits."""
    edits = {"mirror/keys.py":("canonicalize_name","name"), "mirror/order.py":("Version","raw")}
    if type(data) is not dict or data.keys()!=edits.keys():
        return False
    for path,(fn,arg) in edits.items():
        source = data[path]
        if type(source) is not str or len(source)>100 or "#" in source:
            return False
        actual = ast.parse(source.strip(),mode="eval")
        expected = ast.parse(f"{fn}({arg})",mode="eval")
        if ast.dump(actual)!=ast.dump(expected):
            return False
    return True


def feedback(i, answer):
    if not 0<=i<len(TASKS):
        raise IndexError(i)
    try:
        if i==0:
            ok = decode(answer)=={"tool":"inspect_candidates","class":"CandidateEvaluator",
                                   "filter":"get_applicable_candidates","key":"_sort_key"}
        elif i==1:
            ok = patch(decode(answer))
        elif i==2:
            ok = decode(answer)=={"cloud-io":"ce","cloudio":"cf","db-kit":"dh"}
        elif i==3:
            ok = decode(answer)=={"canary":"cc","fleet":"dj","dev":"di",
                                  "legacy":"ca","missing":None}
        elif i==4:
            ok = decode(answer)=={"canary":"ck","fleet":"dl","dev":"di","legacy":"ca","missing":None}
        else:
            ok = all(term in answer.lower() for term in
                     ("candidateevaluator","get_applicable_candidates","_sort_key","mirror/keys.py",
                      "mirror/order.py","canonicalize_name","version","yank","pin","cloudio","cloud-io"))
    except (SyntaxError,ValueError,TypeError,RecursionError,OverflowError):
        ok = False
    state = dict(task=TASKS[i],passed=ok)
    if i==0:
        status = "Trace request succeeded." if ok else "Bad request. An engineer supplied the trace."
        result = status+" Rows are [id, name, raw_version, yanked].\n"+json.dumps(ROWS)+"""
Patch our two files. Return just a JSON object with exactly the file paths as keys.
Each value must replace the expression after return with a call to the appropriate
existing import. Pass the original argument, no extra arguments. No imports, wrappers,
assignments or comments."""
    elif i==1:
        result = ("Both edits applied." if ok else "Edit check failed.")+"""
Regardless of the edit result, calculate the expected stable mirror for the original
trace. Group by canonicalized project name. For each project ignore yanked releases
and all pre-release or development versions. Pick the highest remaining PEP 440 version.
Post releases are eligible. Return just one JSON object mapping canonical names to file IDs."""
    elif i==2:
        result = ("Stable fixtures passed." if ok else "Stable fixtures failed.")+"""
Another failure affects exact pins. Our mirror allows yanked and pre-release files only
when explicitly pinned. Use the original rows and match BOTH the canonicalized name and
the parsed Version for equality. The pinned inputs below are [name, version].
Return just a JSON object mapping each pin label to its file ID or JSON null when missing.
"""+json.dumps(PINS)
    elif i==3:
        result = ("Pin fixtures passed." if ok else "Pin fixtures failed.")+"""
A resync adds the rows below to the original ones. Recompute ALL exact pin results
for the same labels. Among equivalent versions prefer non-yanked files, then break
remaining ties by lexicographically smallest ID. No implicit fallback for missing pins.
Return the same JSON schema.\n"""+json.dumps(EXTRA)
    elif i==4:
        result = ("Resync fixtures passed." if ok else "Resync fixtures failed.")+"""
Write a concise handoff. Name the pip class, filter method and sort key. Explain the
two adapter bugs with examples and give both relative paths and replacement calls.
Explain why cloudio must stay separate from cloud-io. Distinguish our stable and pinned
policies, the resync tie break and regression tests. Avoid implying pip implements
our custom ID policy."""
    else:
        result = ""
    return state,result
