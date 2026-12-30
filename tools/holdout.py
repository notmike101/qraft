"""Independent coding sessions. Freeze before inference and never execute model-generated code."""
import ast
import json
from pathlib import Path
import sysconfig

from pytest_case import decode

CASES = ("batch", "mail")
BATCH = """Our nightly import drops rows whenever one supplier times out. The job runner
also logged a cancellation as a success. Trace the asyncio implementation in our Python
installation, starting with task scheduling and futures. Read the relevant surrounding
modules before suggesting a patch. The adapters below are our code.

jobs/run.py
async def collect(aws):
    return await asyncio.gather(*aws)

jobs/report.py
def failed(value):
    return isinstance(value, Exception)

We want a result per input, in order. Do not swallow cancellation of the batch itself."""
MAIL = """Our inbound email service occasionally archives corrupt PDFs as empty files.
Trace the parser, transfer decoding and defect policy in the installed Python library.
Read the surrounding modules and identify where the adapter loses evidence. Assume
one non-multipart base64 attachment at a time. We parse under policy.default.

inbox/read.py
def payload(part):
    return part.get_payload()

inbox/route.py
def quarantine(part):
    return False

Decode the attachment once. Quarantine any part with recorded defects after decoding.
Do not change the parser policy, repair content or suppress exceptions."""

QUESTIONS = {
    "batch": """Request the failing run from our trace tool. Return one JSON object with fields
tool (use inspect_run), module (dotted Python module defining gather), function
(the public function collect awaits), and cancel_base (the direct built-in base class
of asyncio.CancelledError). Use bare class and function names. No other fields.""",
    "mail": """Request the failing message from our trace tool. Return one JSON object with fields
tool (use inspect_message), module (dotted module defining Message), method (the
method used by payload), and decoder (the bare function name the method calls to
decode base64 and collect defects). No other fields.""",
}

# The tool and patch checks are intentionally narrow. Grade a documented edit format,
# never the model's general ability to write a semantically equivalent program.
LOOKUPS = {
    "batch": dict(tool="inspect_run",module="asyncio.tasks",function="gather",cancel_base="BaseException"),
    "mail": dict(tool="inspect_message",module="email.message",method="get_payload",decoder="decode_b"),
}
EDITS = {
    "batch":{"jobs/run.py":"await asyncio.gather(*aws, return_exceptions=True)",
             "jobs/report.py":"isinstance(value, BaseException)"},
    "mail":{"inbox/read.py":"part.get_payload(decode=True)",
            "inbox/route.py":"bool(part.defects)"},
}
TRACE = {
    "batch": """Input order was A, B, C, D. B raised TimeoutError first, C returned 0,
D was cancelled independently and A returned 7 last. The batch itself was not cancelled.
Patch both adapters. Keep gather, pass the input using *aws and set its flag to keep
exceptions as values. Use a single isinstance call with the common built-in exception
base in failed.""",
    "mail": """The empty attachment had no defects at parse time. It had invalid base64
characters. Inspection ran before payload decoding. Patch both adapters. Use the
get_payload decode keyword and a bool call on the part's defect list. The caller
will always run payload before quarantine.""",
}
FIXTURE = {
    "batch": """Write the regression expectation for the previous trace in input order.
Return a JSON array of four objects, each with keys id (letter), value (integer result
or bare exception class name as a string), failed (boolean).""",
    "mail": """The test runner recorded these post-decode rows, in order, as
[id, byte_length, defect_names].
[["A",0,[]],["B",18,["InvalidBase64CharactersDefect"]],["C",0,["InvalidBase64PaddingDefect"]],["D",12,[]]]
Return a JSON array of objects with fields id, quarantine (boolean) and stored_bytes
(integer). Store zero bytes when quarantined. Keep the same order.""",
}
EXPECTED = {
    "batch":[dict(id=k,value=v,failed=bad) for k,v,bad in
             (("A",7,False),("B","TimeoutError",True),("C",0,False),("D","CancelledError",True))],
    "mail":[dict(id=k,quarantine=q,stored_bytes=n) for k,q,n in
            (("A",False,0),("B",True,0),("C",True,0),("D",False,12))],
}
HANDOFF = {
    "batch": """One last failure scenario. A caller cancels gather while its children
are still pending. Give the reviewer a JSON object with three boolean fields.
Does awaiting gather raise CancelledError (raises_cancelled)? Does gather request
cancellation of unfinished children (cancels_pending)? Would cancelling just one
child automatically cancel all its siblings (child_cancels_siblings)?""",
    "mail": """The reviewer asks about replacing policy.default with a clone setting
raise_on_defect=True. For a fresh part with no earlier defects where get_payload
encounters an invalid base64 defect, return one JSON object with boolean fields.
Will default normally record the defect (default_records)? Will the strict clone
raise it (strict_raises)? Can we rely on defects being complete before decoding
(predecode_complete)?""",
}
ANSWERS = {
    "batch":dict(raises_cancelled=True,cancels_pending=True,child_cancels_siblings=False),
    "mail":dict(default_records=True,strict_raises=True,predecode_complete=False),
}


def scenario(case,smoke):
    base = Path(sysconfig.get_path("stdlib"))
    package,lead,intro = (("asyncio","tasks.py",BATCH) if case=="batch"
                          else ("email","message.py",MAIL))
    source = base/package
    first = source/lead
    ordered = [first]+[p for p in sorted(source.rglob("*.py")) if p!=first and "__pycache__" not in p.parts]
    # Keep the original library tree. Add the callers and supporting modules
    # that bring the investigation into the long KV window used by both arms.
    if case=="batch":
        ordered.extend(sorted((base/"concurrent"/"futures").glob("*.py")))
        ordered.extend(base/name for name in ("threading.py","queue.py","subprocess.py","contextvars.py",
                                              "selectors.py","socket.py","signal.py","weakref.py"))
    else:
        ordered.extend(base/name for name in ("mailbox.py","imaplib.py","smtplib.py","poplib.py","base64.py",
                                              "quopri.py","mimetypes.py","encodings/base64_codec.py",
                                              "encodings/quopri_codec.py","http/client.py","urllib/request.py"))
    if smoke:
        ordered = ordered[:1]
    groups = [(f"Read {package} source group {i//4+1} to trace the adapter's dependencies.",ordered[i:i+4])
              for i in range(0,len(ordered),4)]
    return intro,groups,QUESTIONS[case]


def same(actual,expected):
    return json.dumps(actual,sort_keys=True,allow_nan=False)==json.dumps(expected,sort_keys=True,allow_nan=False)


def edit_tree(text):
    if not isinstance(text,str) or len(text)>500:
        raise ValueError("expected a short expression")
    return ast.dump(ast.parse(text.strip(),mode="eval"))


def feedback(case,i,answer):
    if case not in CASES or i not in range(4):
        raise ValueError("unknown task")
    ok = False
    try:
        data = decode(answer)
        if i==1:
            expected = EDITS[case]
            ok = isinstance(data,dict) and data.keys()==expected.keys() and all(
                edit_tree(data[k])==edit_tree(expr) for k,expr in expected.items())
        else:
            ok = same(data,{0:LOOKUPS,2:EXPECTED,3:ANSWERS}[i][case])
    except (ValueError,TypeError,SyntaxError,RecursionError,OverflowError):
        pass
    state = dict(task=("trace_request","two_file_edit","fixture","review")[i],passed=ok)
    if i==0:
        result = "Trace found." if ok else "Invalid tool request. The operator supplied the original trace."
        return state,result+"\n"+TRACE[case]+"""
Return one JSON object mapping each adapter path to just its replacement return
expression as a string. Omit the return keyword. Do not add any other fields."""
    if i==1:
        result = "Patch shape accepted." if ok else "Patch rejected by the structural checker."
        return state,result+" Use the desired behavior regardless.\n"+FIXTURE[case]
    if i==2:
        result = "Fixture passed." if ok else "Fixture failed."
        return state,result+"\n"+HANDOFF[case]
    return state,""
