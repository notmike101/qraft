"""Resume a real cache investigation and check a report query against local trace rows."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3

PRIOR="agent27-lane"
ASK="""I got handed a report saying we uploaded about 886 MB over PCIe during just four
verification rounds in v28-bias32. That sounds odd for a warm cache. Can you check whether the
report is right? We have the exported Nsight Systems database here. Start with a single JSON
request for the schema and a breakdown, {"inspect":"v28-bias32"}. Don't change any engine code."""
SCHEMA="""CUPTI_ACTIVITY_KIND_MEMCPY(streamId INTEGER,copyKind INTEGER,bytes INTEGER).
1 = Host-to-Device, 2 = Device-to-Host, 8 = Device-to-Device. Other values are out of scope."""
FIELDS="streamId,copyKind,bytes"
TABLE="CUPTI_ACTIVITY_KIND_MEMCPY"

def prepare(root,smoke):
    from agent15 import reuse,save,dump
    if smoke:
        root.mkdir()
        save(root/"turn-0.txt","Investigate the GPU report.")
        entries=[]
        i=0
    else:
        reuse(root,PRIOR,"cache")
        entries=json.loads((root/"manifest.json").read_text())
        i=len(list(root.glob("action-*.txt")))
        # Reuse the actual earlier answers and user/tool feedback, including mistakes.
        for k in range(4):
            shutil.copyfile(Path("results")/PRIOR/f"answer-{k}.txt",root/f"action-{i}.txt")
            if k<3:
                shutil.copyfile(Path("results")/(PRIOR+"-inputs")/f"turn-{k+1}.txt",root/f"result-{i}.txt")
            else:
                save(root/f"result-{i}.txt","That handoff is old now. Catch up on the changes to the expert cache, projections and reporting code, then help me investigate a discrepancy.")
            i+=1
    save(root/"case.txt","transfers")
    groups=[
        ("Check the performance notes since our last session.", "PAGES150.md SHARED150.md HEAD150.md LANES150.md"),
        ("Check the measurement path and the latest profiler comparisons.",
         "tools/agent_report.py tools/agent_dashboard.py tools/trace_groups.py tools/profile19.ps1 tools/round_cost.py tools/compare27.py tools/compare28.py tools/host_summary.py tools/suite22.py"),
    ]
    if smoke:
        groups=groups[-1:]
    for j,(title,files) in enumerate(groups):
        names=[]
        body=[]
        for file in files.split():
            data=Path(file).read_bytes()
            sha=hashlib.sha256(data).hexdigest()
            if any(d["sha256"]==sha for d in entries):
                continue
            names.append(file)
            entries.append(dict(group=i,path=file,sha256=sha,bytes=len(data)))
            body.append("--- "+file+" ---\n"+data.decode("utf-8-sig"))
        assert names
        save(root/f"action-{i}.txt",title+"\n"+json.dumps(dict(tool="read_files",paths=names)))
        save(root/f"result-{i}.txt","read_files returned\n"+"\n".join(body)+("\n\nUser follow-up\n"+ASK if j+1==len(groups) else "Please check how the current report is derived."))
        i+=1
    dump(root/"manifest.json",entries)

def rows():
    path=Path("profiles/v28-bias32.sqlite").resolve().as_uri()+"?mode=ro"
    db=sqlite3.connect(path,uri=True)
    try:
        events=db.execute(f"SELECT {FIELDS} FROM {TABLE} ORDER BY start").fetchall()
        assert len(events)==320 and {e[1] for e in events}=={1,2,8}
        return events
    finally:
        db.close()

def totals(events,by_stream):
    def sums(part):
        return tuple(sum(b for _,kind,b in part if kind==direction) for direction in (1,2))
    if not by_stream:
        return [sums(events)]
    return [(stream,*sums([e for e in events if e[0]==stream])) for stream in sorted({e[0] for e in events})]

def query(sql,events):
    # Empty in-memory DB with only three integer columns, bounded to one aggregate SELECT.
    # No extension loading, input paths, subqueries or arbitrary functions.
    if not sql or len(sql)>1500 or "\x00" in sql or len(re.findall(r"\bselect\b",sql,re.I))!=1 or not re.match(r"^select\b",sql,re.I):
        raise ValueError("return a single SELECT up to 1500 characters")
    db=sqlite3.connect(":memory:")
    try:
        db.execute(f"CREATE TABLE {TABLE}(streamId INTEGER,copyKind INTEGER,bytes INTEGER)")
        db.executemany(f"INSERT INTO {TABLE} VALUES(?,?,?)",events)
        db.execute("PRAGMA query_only=ON")
        def guard(code,a,b,db_name,trigger):
            permitted=(code==sqlite3.SQLITE_SELECT or
                       (code==sqlite3.SQLITE_READ and a==TABLE) or
                       (code==sqlite3.SQLITE_FUNCTION and b in ("coalesce","sum","ifnull","iif","total","count")))
            return sqlite3.SQLITE_OK if permitted else sqlite3.SQLITE_DENY
        db.set_authorizer(guard)
        db.setlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH,30)
        db.setlimit(sqlite3.SQLITE_LIMIT_COLUMN,6)
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH,8192)
        db.setlimit(sqlite3.SQLITE_LIMIT_VDBE_OP,2048)
        db.set_progress_handler(lambda:1,100000)
        return db.execute(sql).fetchmany(5)
    finally:
        db.close()

def check(answer,by_stream):
    events=rows()
    examples={"capture":events,"empty":[],"download only":[(7,2,34)],"local only":[(2,8,45)],
              "mixed":[(9,1,3),(9,1,4),(9,8,8000),(12,2,5),(3,8,4),(12,1,2**33),(1,0,2)]}
    result=dict(task="Per-stream SQL" if by_stream else "Total SQL",passed=False)
    sql=answer.strip()
    match=re.fullmatch(r"```(?:sql|sqlite)?\s*(.*?)\s*```",sql,re.S|re.I)
    if match:
        sql=match[1]
    try:
        failures={}
        for name,sample in examples.items():
            expected=totals(sample,by_stream)
            actual=query(sql,sample)
            if expected!=actual or any(type(value)!=int for row in actual for value in row):
                failures[name]=dict(expected=expected,actual=repr(actual)[:240])
        result.update(passed=not failures,failures=failures,tests=len(examples))
    except (ValueError,sqlite3.Error,MemoryError,OverflowError) as e:
        result["error"]=str(e)[:140]
    return result

def feedback(i,answer):
    events=rows()
    if i==0:
        try:
            passed=json.loads(answer)=={"inspect":"v28-bias32"}
        except (ValueError,RecursionError):
            passed=False
        result=dict(task="Inspect GPU trace",passed=passed)
        breakdown=[(kind,len(part),sum(e[2] for e in part)) for kind in (1,2,8)
                   for part in [[e for e in events if e[1]==kind]]]
        return result,("Inspector output" if passed else "Call invalid. I ran the inspector for you.")+"\n"+SCHEMA+"\nKind, copies, bytes\n"+json.dumps(breakdown)+"""
Here is the old query. SELECT sum(bytes) FROM CUPTI_ACTIVITY_KIND_MEMCPY;
Can you replace it with a single SQLite SELECT returning one row, two integer columns in order,
upload bytes and download bytes? Return zero for missing directions, including an empty trace.
Ignore everything but kinds 1 and 2. Just send SQL so the test tool can run it."""
    if i==1:
        result=check(answer,False)
        return result,"Test results\n"+json.dumps(result)+"""
I also need the per-stream version for a chart. Return streamId, upload bytes, download bytes.
Keep every stream present, even ones with no host traffic. Empty input gives no rows.
Use integer zeros and sort by streamId ascending. Reply only with the new SELECT."""
    if i==2:
        result=check(answer,True)
        return result,"Per-stream tests\n"+json.dumps(result)+"""
Can you write up what happened for the team? Show the upload, download and device-local byte
counts, explain what these four rounds actually measure, include the corrected per-stream query
and mention any tests still failing. Should we change the expert eviction policy based on this?
Keep it to 300 words. There's a larger unprofiled test, so be clear on the limits."""
    plain=answer.replace(",","").lower()
    counts=[sum(b for _,kind,b in events if kind==k) for k in (1,2,8)]
    snippets=re.findall(r"```(?:sql|sqlite)?\s*(select.*?)```",answer,re.I|re.S)
    cues=dict(counts=all(str(n) in plain for n in counts),concise=0<len(answer.split())<=300,
              query=any(check(sql.strip(),True)["passed"] for sql in snippets),
              scope="profil" in plain and ("expert" in plain or "evict" in plain))
    return dict(task="Handoff cues",passed=all(cues.values()),cues=cues),None
