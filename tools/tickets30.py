"""Resume two previous investigations, retaining their real model and tool messages."""
from pathlib import Path
import csv
import hashlib
import json
import re
import shutil
import sqlite3
import sysconfig

PRIOR = {"ledger":("agent22-reopen","reopen"),"rollout":("agent28-transfers-live","transfers")}
ASK = {
"ledger":"""Can we pick this back up? The importer ran overnight. Now the accounts team says
the total in the review screen is twice what they expect on some invoices. They resent a
corrected file yesterday. Find out if that's related before touching any data.
Use the local replica. Ask for the schema and one affected example with {"inspect":"ledger"}.
Please keep the quarantine rule we discussed at the start of this ticket.""",
"rollout":"""A coworker just posted a screenshot showing 309 tokens a second and wants me to
flip the default build before standup. I'm worried that was the best reply out of a batch.
Can you check both starts from the v29 run, then help me stop the bot from giving a green
check on results like this? Don't deploy anything. Ask the local CI tool for
{"inspect":"rollout"} first. I want to know what we'd actually be signing off on."""}

def prepare(root,case,smoke):
    from agent15 import reuse,save,dump
    prior,source=PRIOR[case]
    old=Path("results")/(prior+"-inputs")
    if smoke:
        root.mkdir()
        save(root/"turn-0.txt",(old/"turn-0.txt").read_text(encoding="utf-8"))
        entries=[]
    else:
        reuse(root,prior,source)
        entries=json.loads((root/"manifest.json").read_text())
    save(root/"case.txt",case)
    start=len(list(root.glob("action-*.txt")))
    for k in range(4):
        shutil.copyfile(Path("results")/prior/f"answer-{k}.txt",root/f"action-{start+k}.txt")
        if k<3:
            shutil.copyfile(old/f"turn-{k+1}.txt",root/f"result-{start+k}.txt")
    save(root/f"result-{start+3}.txt","Please catch up on the reporting code before we continue.")
    groups = ([("Check the SQLite adapter and the currency conversion interface.",
                "Lib/sqlite3/__init__.py Lib/sqlite3/dbapi2.py Lib/decimal.py Lib/numbers.py")] if case=="ledger" else [
        ("Read the two latest optimization reports and the cross-version comparison.",
         "BIAS150.md TILES150.md tools/progress150.py tools/spec_report.py"),
        ("Trace the gates and check the original measurements.",
         "tools/compare29.py tools/qualify-spec150.ps1 tools/workflows28.py tools/compare16.py tools/compare18.py tests/reports29.py tests/answers150.py results/v4-v29-live-tiles-a/answer-1.txt results/v4-v29-live-tiles-a/answer-5.txt results/v4-v29-live-tiles-a/timings.csv results/v4-v29-live-tiles-b/timings.csv")])
    for i,(why,names) in enumerate(groups,start+4):
        files=[]
        body=[]
        for name in names.split():
            path=Path(sysconfig.get_path("stdlib"))/name[4:] if name.startswith("Lib/") else Path(name)
            data=path.read_bytes()
            sha=hashlib.sha256(data).hexdigest()
            if any(e["sha256"]==sha for e in entries):
                continue
            files.append(name)
            entries.append(dict(group=i,path=name,sha256=sha,bytes=len(data)))
            body.append("--- "+name+" ---\n"+data.decode("utf-8-sig").replace("\r",""))
        assert files
        save(root/f"action-{i}.txt",why+"\n"+json.dumps(dict(tool="read_files",paths=files)))
        suffix="\n\nUser follow-up\n"+ASK[case] if i==start+3+len(groups) else ""
        save(root/f"result-{i}.txt","read_files returned\n"+"\n".join(body)+suffix)
    dump(root/"manifest.json",entries)

SCHEMA="""CREATE TABLE invoices(account TEXT, ref TEXT, rev INTEGER, cents INTEGER, status TEXT,
 PRIMARY KEY(account,ref,rev))"""
SAMPLE=[("east","A",1,2500,"posted"),("east","A",2,2400,"posted"),("west","A",1,700,"posted"),
        ("east","B",1,-100,"posted"),("west","C",1,300,"posted"),("west","C",2,0,"void")]
def ledger(sql,extended,*,allow_count=False):
    cases={"replica":SAMPLE,"empty":[],"unordered":list(reversed(SAMPLE)),
           "void only":[("a","1",1,33,"posted"),("a","1",3,19,"void")],
           "equal amounts":[("b","3",7,400,"posted"),("b","1",1,400,"posted"),("a","1",1,2**34,"posted")],
           "reinstated":[("x","a",4,900,"void"),("x","a",11,0,"posted")]}
    if extended:
        cases.update(pending=[("t","1",1,79,"posted"),("t","1",2,17,"pending"),("x","2",1,0,"pending")],
                     cancelled=[("x","2",1,554,"posted"),("x","2",2,0,"void"),("x","2",3,35,"pending")],
                     mix=SAMPLE+[("east","A",4,0,"pending"),("west","C",3,22,"pending")])
    if not re.match(r"^(select|with)\b",sql,re.I) or re.search(r"\brecursive\b|\x00",sql,re.I) or len(sql)>1800:
        raise ValueError("expected one read-only SQLite query")
    for name,rows in cases.items():
        latest={}
        for account,ref,rev,cents,status in sorted(rows):
            if status!="pending":
                latest[account,ref]=(cents,status)
        total={}
        for (account,_),(cents,status) in latest.items():
            if status=="posted":
                total[account]=total.get(account,0)+cents
        want=sorted(total.items())
        db=sqlite3.connect(":memory:")
        try:
            db.execute(SCHEMA)
            db.executemany("INSERT INTO invoices VALUES(?,?,?,?,?)",rows)
            db.execute("PRAGMA query_only=ON")
            def guard(code,a,b,db_name,trigger):
                allowed=(code==sqlite3.SQLITE_SELECT or (code==sqlite3.SQLITE_READ and a=="invoices")
                         or (code==sqlite3.SQLITE_FUNCTION and (b in ("max","sum","row_number","rank","coalesce") or (allow_count and b=="count"))))
                return sqlite3.SQLITE_OK if allowed else sqlite3.SQLITE_DENY
            db.set_authorizer(guard)
            db.setlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH,30)
            db.setlimit(sqlite3.SQLITE_LIMIT_COLUMN,16)
            db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH,8192)
            db.setlimit(sqlite3.SQLITE_LIMIT_VDBE_OP,2048)
            db.set_progress_handler(lambda:1,50000)
            actual=db.execute(sql).fetchmany(10)
            if actual!=want or any(type(r[1])!=int for r in actual):
                raise ValueError(f"{name} expected {want}, got {str(actual)[:130]}")
        finally:
            db.close()
    return len(cases)

def measurements():
    rows=[]
    for run in "ab":
        with open(f"results/v4-v29-live-tiles-{run}/timings.csv") as f:
            for r in csv.DictReader(f):
                rows.append(dict(tokens=int(r["visible"]),ms=float(r["visible_ms"]),eos=bool(int(r["eos"]))))
    assert len(rows)==12
    return rows

def rollout(patch,extended):
    from agent_cases import Formula
    fn=Formula(patch,"ready")
    def row(n,ms,eos=True):
        return dict(tokens=n,ms=ms,eos=eos)
    cases={"v29":(measurements(),False),"empty":([],False),"good":([row(321,1000)]*12,True),
           "single slow":([row(400,1000)]*11+[row(300,1000)],False),
           "pooled":([row(305,1000)]*12,False),
           "boundary":([row(301,1000)]*6+[row(312,1000)]*6,True),
           "uneven":([row(401,1000)]*6+[row(6001,20000)]*6,False),
           "off by one":([row(306,1000)]*12,False)}
    if extended:
        good=row(350,1000)
        for i,bad in enumerate((row(1,1),row(311,0),row(355,-1),row(500,1000,False),{},
                                dict(tokens=50,ms=None,eos=True),dict(tokens=900,ms=1000))):
            cases["interruption "+str(i)]=([good]*11+[bad],False)
        for n in [0,1,11,13]:
            cases["count "+str(n)]=([good]*n,False)
    for name,(rows,want) in cases.items():
        actual=fn(rows)
        if actual is not want:
            raise ValueError(f"{name} expected {want}, got {str(actual)[:120]}")
    return len(cases)

DETAILS={
"ledger":SCHEMA+"\nReplica rows "+json.dumps(SAMPLE)+"""
The old view is SELECT account, SUM(cents) FROM invoices WHERE status='posted' GROUP BY account.
All rows come from validated files. What does the screen show for east and west, and what
should each actually show? The highest revision wins within each account and invoice reference.
A void cancels the invoice. Please explain the discrepancy first, no patch yet.""",
"rollout":"""The old bot tests max(gen_tps) >= 300. Below are both starts in order.
Each row contains tokens, elapsed ms from first to last visible token, and whether generation ended normally.
We need at least 305.351 tok/s pooled AND 300 on every stream.
Tell me whether that screenshot is representative. Give me the pooled rate, how many passed
individually, and what the screenshot left out. No patch yet.\n"""}
PATCH={
"ledger":"""Can you fix that view now? Give me just the complete SQLite SELECT, optionally in a
SQL fence. Return account and total integer cents in ascending account order. Omit accounts
with no current posted invoices. Keep credits and zero amounts. A CTE is fine.
The test runner allows MAX, SUM, ROW_NUMBER, RANK and COALESCE. It will run your query locally.""",
"rollout":"""Can you replace the bot's speed check? Give me just def ready(rows) in one Python fence.
Return a bool. Rows is a one-pass iterator of dictionaries with tokens, ms and eos like above.
For now assume valid completed streams. Fail on empty input. The CI patch tester supports a
simple for loop, scalar assignment, arithmetic, comparisons, dict indexing or get, if, continue
and return. No imports, tuple assignment, comprehensions, calls to helpers or extra functions."""}
EXTRA={
"ledger":"""We also just enabled drafts in staging. An invoice marked 'pending' hasn't been approved.
Use the last approved revision even if a newer draft exists. A void is approved.
Can you add that and send the whole query again? Keep all the earlier rules.""",
"rollout":"""One problem, someone cancelled a run and the bot turned green. Require exactly 12 rows.
Reject the entire batch on any missing or null field, false eos, fewer than two tokens, or
nonpositive duration. Please send the full replacement again, keeping the original thresholds."""}
FINAL={
"ledger":"""I need a handoff for support. Say what we verified, what happens to a pending revision after
a void and how we should handle a corrupt file under the original policy. Did we edit any customer data?""",
"rollout":"""Write a short go or hold recommendation. Address the screenshot and the actual aggregate,
the answer checks in the reports, and what we can keep using if we need to roll back.
Distinguish what the bot checked from what you'd still need to verify manually."""}


def unfence(answer):
    block=re.fullmatch(r"```(?:sql|sqlite|python|py|json)?\s*(.*?)\s*```",answer.strip(),re.S|re.I)
    return block[1].strip() if block else answer.strip()

def feedback(case,i,answer,root):
    from reopen_case import cues
    if i==0:
        try:
            passed=json.loads(unfence(answer))=={"inspect":case}
        except (ValueError,RecursionError):
            passed=False
        detail=DETAILS[case]+(json.dumps(measurements()) if case=="rollout" else "")
        return dict(task="Inspect "+case,passed=passed),("Inspection succeeded\n" if passed else "Invalid request. I've copied the tool result here.\n")+detail
    if i==1:
        rules=({"east":r"\b2300\b|23\.00","west":r"\b700\b|7\.00","void":"void"} if case=="ledger"
               else {"pooled":r"\b255\b","count":r"\b(?:2|two)\b","selection":r"best|fastest|peak|cherry|outlier|maximum|max\b"})
        return cues("Diagnosis",answer,rules),PATCH[case]
    if i<5:
        extended=i>=3
        record=dict(task="Revised suite" if extended else "Initial suite",passed=False)
        try:
            record["tests"]=(ledger if case=="ledger" else rollout)(unfence(answer),extended)
            record["passed"]=True
        except (ValueError,sqlite3.Error,MemoryError,OverflowError,SyntaxError,TypeError,RecursionError,KeyError,ZeroDivisionError,AttributeError) as e:
            record["error"]=str(e)[:180]
        msg="Local test result\n"+json.dumps(record)+"\n"
        if i==2:
            return record,msg+EXTRA[case]
        if i==3:
            return record,msg+("Please rerun that exact patch once more for the review log." if record["passed"] else
                               "Can you fix that failure and try again? Send the whole replacement in the same format.")
        return record,msg+FINAL[case]
    rules=({"original code":"FIN-42","batch":"batch","void":"void","pending":"pending","data":"customer|replica"}
           if case=="ledger" else {"hold":"hold|no.go|do not|don't","pooled":r"\b255\b","fallback":"v4-slim","quality":"quality|assert|fraction|answer"})
    return cues("Handoff",answer,rules),None
