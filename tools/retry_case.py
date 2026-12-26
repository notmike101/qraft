"""Offline CI incident. HTTPResponse consumes recorded responses. No network or generated code."""
import re
import io
import json
import http.client
import sysconfig
from pathlib import Path

START = {"methods":["GET","POST"],"statuses":[500,502,503],"attempts":4,
         "base_ms":500,"retry_after":False}
INTRO = """Our build job started running for ten minutes after the mirror got busy. Sometimes it
publishes the same artifact twice. Can you trace requests from the Python runner to the HTTP
client and figure out what we can fix in config? No network requests or releases please.
One constraint from the release team is that publishing is a POST without an idempotency key.
Even after a 503, we must never make a second publish attempt. Keep the existing 502 recovery."""
QUESTION = """I found the staging traces. The mirror logs show us hitting it again half a second
after it told us to wait two seconds. The release team also saw two uploads for one job.
Can you reproduce this locally and fix runner/retry.json? Don't change the client.
Use one JSON tool call per reply. Start by running {"test":"staging"} or reading
{"read":"runner/retry.json"} or {"read":"client.py"}. To edit, send {"patch":{...}}
with only the fields you want to change. It merges and runs the tests.
We need to retry downloads on 429 and 503. We only have time for three attempts total,
with the existing half-second exponential backoff when Retry-After is missing or invalid.
500 is permanent here. I'll check the rollout with you once the tests are green."""
CLIENT = """Each request uses one policy. attempts counts the first request. methods and statuses
are allowlists. retry_after=true uses integer Retry-After seconds in preference to backoff.
Absent or malformed headers use base_ms * 2**retry_index starting at index 0.
Only fields in runner/retry.json are supported. The patch tool replaces arrays in full."""
EXTRA = """The registry owner just reminded me our existence check uses HEAD, and sometimes
gets a 429 too. Can you include HEAD with the same policy and verify everything still passes?
You have two more calls, either patch or run {"test":"all"}. Keep the upload guarantee."""
CASES = [
    ("throttle","GET",[(429,"2"),(200,None)],(200,[2000])),
    ("busy","GET",[(503,"3"),(200,None)],(200,[3000])),
    ("publish","POST",[(503,None),(201,None)],(503,[])),
    ("upstream","GET",[(502,None),(200,None)],(200,[500])),
    ("permanent","GET",[(500,None),(200,None)],(500,[])),
    ("limit","GET",[(503,"oops"),(429,None),(503,None),(200,None)],(503,[500,1000])),
    ("missing","GET",[(404,None),(200,None)],(404,[])),
    ("post_throttle","POST",[(429,"1"),(201,None)],(429,[])),
    ("probe","HEAD",[(429,"2"),(503,None),(200,None)],(200,[2000,1000])),
    ("probe_502","HEAD",[(502,None),(200,None)],(200,[500])),
]

def scenario():
    lib=Path(sysconfig.get_path("stdlib"))
    def files(names):
        return [lib/(name+".py") for name in names.split()]
    groups=[
        ("Check how the registry client parses status codes, retries redirects and reads response headers.",
         files("http/client http/__init__ urllib/request urllib/error urllib/parse email/message email/parser email/feedparser")),
        ("Trace connection setup and what the client reports after a timeout.",
         files("socket ssl selectors http/server socketserver")),
        ("Understand how the build runner schedules jobs and propagates errors on Windows.",
         files("concurrent/futures/_base concurrent/futures/thread threading queue subprocess asyncio/tasks asyncio/futures asyncio/timeouts")),
        ("Inspect how JSON policy moves into the runner and how log records are formatted.",
         files("json/__init__ json/decoder json/encoder json/scanner logging/__init__")),
        ("Look for existing mocking utilities and test infrastructure for an offline reproducer.",
         files("unittest/mock unittest/case unittest/async_case unittest/runner unittest/result")),
    ]
    return INTRO,groups,QUESTION

class Recording:
    def __init__(self,status,header):
        line="" if header is None else f"Retry-After: {header}\r\n"
        self.wire=f"HTTP/1.1 {status} response\r\n{line}Content-Length: 0\r\n\r\n".encode("ascii")

    def makefile(self,mode):
        return io.BytesIO(self.wire)

def run(policy,case):
    name,method,sequence,expected=case
    delays=[]
    for attempt,(status,header) in enumerate(sequence,1):
        with http.client.HTTPResponse(Recording(status,header),method=method) as response:
            response.begin()
            actual=response.status
            value=response.getheader("retry-after","")
        if (method not in policy["methods"] or actual not in policy["statuses"]
                or attempt>=policy["attempts"] or attempt==len(sequence)):
            break
        delays.append(int(value)*1000 if policy["retry_after"] and value.isdigit()
                      else policy["base_ms"]*2**(attempt-1))
    observed=(actual,delays)
    result=dict(case=name,passed=observed==expected)
    if not result["passed"]:
        result.update(method=method,expected=expected,observed=observed)
    return result

def merge(policy,patch):
    if type(patch)!=dict or not patch or set(patch)-set(START):
        raise ValueError("expected existing config fields")
    updated={**policy,**patch}
    for key,kind,allowed in (("methods",str,("GET","HEAD","POST")),("statuses",int,range(400,600))):
        a=updated[key]
        if type(a)!=list or len(a)>12 or any(type(x)!=kind or x not in allowed for x in a) or len(set(a))!=len(a):
            raise ValueError("invalid "+key)
    for key,lo,hi in (("attempts",1,8),("base_ms",1,60000)):
        if type(updated[key])!=int or not lo<=updated[key]<=hi:
            raise ValueError("invalid "+key)
    if type(updated["retry_after"])!=bool:
        raise ValueError("expected boolean retry_after")
    return updated

def feedback(i,answer,root):
    state=root/"retry.json"
    data=json.loads(state.read_text()) if i else dict(policy=START,reproduced=False,edits=0)
    if i==5:
        tests=[run(data["policy"],c) for c in CASES]
        text=answer.lower()
        cues=dict(upload="post" in text,probe="head" in text,header="retry-after" in text,
                  budget="three" in text or "3" in text,concise=0<len(answer.split())<=200)
        verified=all(t["passed"] for t in tests)
        return dict(task="Rollout note cues",passed=verified and all(cues.values()),
                    verified=verified,cues=cues,tests=tests,**data),None
    verdict=dict(task="Tool request",passed=False)
    try:
        if (root/"accept-fence.txt").is_file():
            match=re.fullmatch(r"\s*```(?:json)?[ \t]*\r?\n([^\x60]+)\r?\n```\s*",answer,re.I)
            if match:
                answer=match[1]
                verdict["unwrapped"]=True
        obj=json.loads(answer)
        if type(obj)!=dict or len(obj)!=1:
            raise ValueError("expected one JSON tool call")
        op,arg=next(iter(obj.items()))
        if op=="read" and arg in ("client.py","runner/retry.json"):
            verdict.update(task="Read "+arg,passed=True,body=CLIENT if arg=="client.py" else data["policy"])
        elif op=="patch" or (op=="test" and arg in ("staging","all")):
            if op=="patch":
                data["policy"]=merge(data["policy"],arg)
                data["edits"]+=1
            tests=[run(data["policy"],c) for c in (CASES if i>=3 else CASES[:-2])]
            ok=all(t["passed"] for t in tests)
            if not data["edits"] and not ok:
                data["reproduced"]=True
            verdict.update(task="Patch and test" if op=="patch" else "Run tests",passed=ok,
                           policy=data["policy"],tests=tests)
        else:
            raise ValueError("unknown tool or argument")
    except (ValueError,RecursionError) as e:
        verdict.update(error=str(e)[:120])
    state.write_text(json.dumps(data,indent=2))
    next_request=["Continue with one JSON tool call.","Last staging call. Please patch or verify with one JSON object.",
                  EXTRA,"Last call. Send a patch or run the full suite as JSON.",
                  "Give me a rollout note in at most 200 words. Include POST, HEAD, Retry-After, the attempt limit, what passed or still fails and how to roll back."][i]
    return verdict,"Tool result (status and delays in ms)\n"+json.dumps(verdict)+"\n"+next_request
