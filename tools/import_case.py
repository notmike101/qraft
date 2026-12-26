"""Windows CSV import incident. Parse literal options only. No model code or paths run."""
import ast
import csv
import gzip
import io
import json
import re
import sysconfig
from pathlib import Path

from agent_cases import code,read_request


def scenario():
    lib=Path(sysconfig.get_path("stdlib"))
    def files(*paths):
        found=[]
        for path in paths:
            p=lib/path
            found.extend(sorted(p.rglob("*.py")) if p.is_dir() else [p])
        return found
    intro="""I'm on call for a Windows desktop app. Finance says their new spreadsheet exports
keep failing in our nightly importer, but the same columns work from our command line
export. Can you look at the Python 3 installation we're shipping? The zip export option,
the plain folder drop and the diagnostic JSON export all use different bits of the library.
We can't share customer data. Stick to the anonymous examples and keep the original files
untouched. If an input really is corrupt, we quarantine the entire batch under code FIN-42.
Don't silently repair it. I need a small patch we can backport today."""
    groups=[
        ("Trace how the CLI resolves its config, input directories and temporary staging.",
         files("argparse.py","configparser.py","pathlib","tempfile.py","shutil.py")),
        ("Check the archive readers and what modes they accept for text.",
         files("zipfile","gzip.py","bz2.py","lzma.py")),
        ("Follow the text and CSV path from raw bytes to a dictionary.",
         files("csv.py","codecs.py","io.py","_pyio.py","encodings/utf_8_sig.py","encodings/utf_8.py")),
        ("Check how bad records show up in the log and the JSON diagnostic.",
         files("logging/__init__.py","logging/handlers.py","json")),
        ("Check how to capture exceptions and mock file handles in our unittest suite.",
         files("unittest/case.py","unittest/mock.py")),
    ]
    question="""I got a tiny repro from support. The traceback points to the lookup here.

# imports/ledger.py
def read_invoice(path):
    with open(path, encoding="utf-8") as stream:
        return [(r["sku"], r["note"]) for r in csv.DictReader(stream)]

KeyError: 'sku'

Can you check what the parser actually receives before we change anything? Our support
tool can return an anonymized diff of either headers, regional_settings or totals.
Send only the tool call as JSON, e.g. {"tool":"compare","view":"totals"}."""
    return intro,groups,question


HEADER=b"sku,note\r\n"
ROW='AZ,"first line\r\nsecond, café"\r\n'.encode()
BOM=b"\xef\xbb\xbf"


def inspect_headers():
    report={}
    for name,raw in (("cli",HEADER+ROW),("sheet",BOM+HEADER+ROW)):
        with io.TextIOWrapper(io.BytesIO(raw),encoding="utf-8") as f:
            reader=csv.DictReader(f)
            report[name]=dict(prefix_hex=raw[:12].hex(" "),columns=reader.fieldnames,row=next(reader))
    return json.dumps(report,ensure_ascii=True,indent=2)


def options(answer,compressed):
    source=code(answer).strip()
    # One with-header only. Extract string literals using syntax, never eval.
    header,=ast.parse(source+"\n    pass").body
    if not isinstance(header,ast.With) or len(header.items)!=1 or len(header.body)!=1:
        raise ValueError("expected a single with header")
    item,=header.items
    call=item.context_expr
    if not (isinstance(call,ast.Call) and ast.unparse(call.func)==("gzip.open" if compressed else "open")
            and isinstance(item.optional_vars,ast.Name) and item.optional_vars.id=="stream"
            and len(call.args) in (1,2) and isinstance(call.args[0],ast.Name) and call.args[0].id=="path"):
        raise ValueError("unexpected function, path, or stream variable")
    kw={}
    for k,v in ([("mode",call.args[1])] if len(call.args)==2 else [])+[(x.arg,x.value) for x in call.keywords]:
        if k not in {"mode","encoding","newline","errors"} or k in kw or not isinstance(v,ast.Constant):
            raise ValueError("unexpected option")
        if type(v.value) not in (str,type(None)):
            raise ValueError("expected a literal string or None")
        kw[k]=v.value
    if kw.get("mode","rb" if compressed else "r") not in ("rt","r") or compressed and kw.get("mode")!="rt":
        raise ValueError("need text read mode")
    if kw.get("encoding","").lower().replace("_","-") not in ("utf-8","utf-8-sig","utf8"):
        raise ValueError("specify an allowed UTF-8 encoding")
    if kw.get("errors","strict") not in ("strict","replace","ignore"):
        raise ValueError("unsupported error mode")
    return {k:v for k,v in kw.items() if k!="mode"}


def exercise(answer,compressed):
    task="gzip reader" if compressed else "plain reader"
    try:
        kw=options(answer,compressed)
        def read(raw):
            if compressed:
                f=gzip.open(io.BytesIO(gzip.compress(raw)),"rt",**kw)
            else:
                f=io.TextIOWrapper(io.BytesIO(raw),**kw)
            with f:
                return [(r["sku"],r["note"]) for r in csv.DictReader(f)]
        checks={}
        sample=[("AZ","first line\r\nsecond, café")]
        for name,data,want in [
                ("plain",HEADER+b"1,ok\r\n",[("1","ok")]),
                ("spreadsheet",BOM+HEADER+b"2,x\r\n",[("2","x")]),
                ("quoted_CRLF",HEADER+ROW,sample),
                ("leading_mark_only",BOM+HEADER+b"3,"+BOM+b"value\r\n",[("3","\ufeffvalue")]),
                ("empty",b"",[]),("bad_bytes",HEADER+b"4,\xff\r\n",None)]:
            try:
                checks[name]=read(data)==want
            except UnicodeDecodeError:
                checks[name]=want is None
            except KeyError:
                checks[name]=False
        return dict(task=task,passed=all(checks.values()),checks=checks)
    except (SyntaxError,TypeError,ValueError,RecursionError,AttributeError) as exc:
        return dict(task=task,passed=False,error="Could not test this header. "+str(exc)[:120])


def feedback(i,answer):
    if i==0:
        ok=read_request(answer,{"tool":"compare","view":"headers"})
        msg="compare returned" if ok else "Wrong or invalid call. Support ran the header comparison manually."
        return dict(task="inspect headers",passed=ok),msg+"\n"+inspect_headers()+"""
Support says the actual note has a CRLF inside the quoted field. We must preserve that too.
Give me only the replacement with line, keeping path and stream, in one Python fence.
Use open with literal options. I'll check it against both export formats."""
    if i in (1,2):
        result=exercise(answer,i==2)
        msg="Local harness tested literal reader settings on in-memory examples.\n"+json.dumps(result)
        if i==1:
            return result,msg+"""
One more wrinkle. Our Linux job gets the same CSV as a single .csv.gz file. Its current line is
with gzip.open(path, "rt", encoding="utf-8") as stream:
Can you give me only the equivalent replacement with line using gzip.open and literal options
in one Python fence? Same requirements as the desktop case."""
        return result,msg+"""
Write the handoff for support. Explain the failure and how to fix both readers, and say what
the local checks actually established. Mention the original incident rule including the code.
We don't need a rewrite of the import pipeline. Keep it under 200 words."""
    checks={k:bool(re.search(pattern,answer,re.I)) for k,pattern in {
        "cause":r"\bBOM\b|byte.order.mark|feff","codec":r"utf[-_]8[-_]sig","newlines":r"newline|CRLF",
        "compressed":r"gzip|\.gz","quarantine":r"quarantin","code":r"FIN-42","tests":r"check|test|example|fixture"}.items()}
    checks["length"]=len(answer.split())<200
    return dict(task="support handoff cues",passed=all(checks.values()),checks=checks),None
