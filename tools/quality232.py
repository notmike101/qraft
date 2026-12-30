"""Score saved fixed answers with the same independent checks across target revisions."""
import ast
import csv
import hashlib
from pathlib import Path
import re
import subprocess
import sys


def check(text):
    return subprocess.run([sys.executable,"-I","tests/quality.py","check"],input=text,encoding="utf8",
                          capture_output=True,timeout=5)


def result(label,turn):
    path = Path("results")/label
    file = "answer.txt" if turn==3 and label=="ref232-fixed" else f"answer-{turn}.txt"
    content = (path/file).read_text(encoding="utf8")
    matches = re.findall(r"\x60{3}(?:py|python)?\s*\n(.*?)\x60{3}",content,re.S)
    code = matches[0] if matches else content
    full = check(code)
    try:
        defs = [s for s in ast.parse(code).body if isinstance(s,(ast.ImportFrom,ast.FunctionDef))]
    except SyntaxError:
        defs = []
    function = check(ast.unparse(ast.Module(body=defs,type_ignores=[])))
    return dict(label=label,turn=turn,key=int(bool(re.search(r"(?m)^#.*730619",content))),
                standalone_integers=int(function.returncode==0 and "100 integer cases passed" in function.stdout),
                standalone_fractional=int("fractional probe True" in function.stdout),
                whole_integers_and_asserts=int(full.returncode==0 and "100 integer cases passed" in full.stdout),
                assertion_error=int("AssertionError" in full.stderr),sha256=hashlib.sha256(content.encode()).hexdigest())


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    rows = [result(label,i) for label in sys.argv[2:] for i in ([3] if label=="ref232-fixed" else range(6))]
    with open(sys.argv[1],"x",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
