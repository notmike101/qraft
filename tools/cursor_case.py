"""A multi-step local debugging session. Model input cannot choose a filesystem path or run arbitrary SQL."""
import json
import re
import sqlite3
import sysconfig
from pathlib import Path

ORIGINAL = "tenant = :tenant AND stamp < :stamp"
FILES = {
    "api.py": """async def export(tenant, before=None):
    cursor = decode(before) if before else (9999, 9999)
    rows = await repo.page(tenant, cursor, limit=2)
    return rows, encode(rows[-1].stamp, rows[-1].id) if rows else None""",
    "repo.py": """# SQLite. All four parameters are bound by name.
async def page(tenant, cursor, limit):
    stamp, id = cursor
    return await db.fetch(SQL, tenant=tenant, stamp=stamp, id=id, limit=limit)
SQL = SELECT tenant, stamp, id FROM events WHERE {where} ORDER BY stamp DESC, id DESC LIMIT :limit""",
    "schema.sql": """CREATE TABLE events (tenant INTEGER NOT NULL, stamp INTEGER NOT NULL, id INTEGER NOT NULL, PRIMARY KEY (tenant,id))
-- stamp is UTC seconds. Multiple events per second are common.""",
}
TOOLS = """Available tools (one JSON object per reply)
{"read":"repo.py"} or read api.py or schema.sql
{"test":"burst"} or test simple or mixed
{"where":"..."} replaces only the WHERE predicate of repo.py and runs the suite.
The patch tool accepts column names, named parameters, comparisons, AND, OR, commas and parentheses.
Use the actual bound parameters. Keep filtering by tenant in the predicate. The runner saves edits locally."""
INTRO = """The audit export drops some rows during busy periods. We page through a SQLite store using
our Python gateway. Could you trace the async reader and serialization path? We're on Windows.
Don't break existing cursors or return somebody else's audit events. We need a small local fix."""
QUESTION = """I have a tiny offline copy of the endpoint now. This happens when a customer exports
several pages after a burst of events. Find out what's going on and fix it. You can inspect the
files and run the reproducer in whatever order makes sense. Please check the change before handing it off.
""" + TOOLS + "\nYou have five tool calls. I'll ask for the PR note separately."


def scenario():
    from agent15 import service
    _, groups, _ = service(None)
    lib = Path(sysconfig.get_path("stdlib"))
    groups.append(("Inspect the SQLite adapter and JSON encoding for cursors and response rows.",
                   sorted((lib/"sqlite3").glob("*.py")) + sorted((lib/"json").glob("*.py"))))
    return INTRO, groups, QUESTION


def validated(expr):
    # Reconstruct from an allowlist. There are no literals, functions, comments,
    # subqueries, assignment targets, DDL or additional statements.
    if not isinstance(expr, str) or not 1 <= len(expr) <= 300:
        raise ValueError("expected a single predicate of up to 300 characters")
    token = re.compile(r":?(?:tenant|stamp|id)\b|(?:and|or)\b|<=|>=|<>|!=|==|[=(),<>]",re.I|re.ASCII)
    parts=[]
    expr=expr.strip()
    while expr:
        found=token.match(expr)
        if not found or len(parts)>=80:
            raise ValueError("unsupported predicate token or expression too long")
        parts.append(found[0].lower())
        expr=expr[found.end():].lstrip()
    if not parts:
        raise ValueError("empty predicate")
    return " ".join(parts)


def run(expr, case):
    predicate=validated(expr)
    rows=[(7,105,1),(7,104,7),(7,103,5),(7,102,2),(7,101,9)]
    if case in ("burst","mixed"):
        rows += [(7,104,8),(7,104,3),(7,104,10),(7,102,12),(7,101,6)]
    if case=="mixed":
        rows += [(8,106,8),(8,104,2),(8,103,4),(8,104,1),(8,99,9)]
    wanted=sorted([r for r in rows if r[0]==7],reverse=True)
    db=sqlite3.connect(":memory:")
    try:
        db.execute(FILES["schema.sql"])
        db.executemany("INSERT INTO events VALUES (?,?,?)",rows)
        db.execute("PRAGMA query_only=ON")
        for limit in (2,1,3,5):
            got=[]
            stamp=id_=9999
            for _ in range(len(rows)+2):
                batch=db.execute("SELECT tenant,stamp,id FROM events WHERE "+predicate+
                                 " ORDER BY stamp DESC,id DESC LIMIT :limit",
                                 dict(tenant=7,stamp=stamp,id=id_,limit=limit)).fetchall()
                if not batch:
                    break
                got.extend(batch)
                if got!=wanted[:len(got)]:
                    break
                _,stamp,id_=got[-1]
            if got!=wanted:
                return dict(case=case,passed=False,page_size=limit,expected=wanted,received=got)
        return dict(case=case,passed=True,rows=len(wanted),page_sizes=[2,1,3,5])
    finally:
        db.close()


def feedback(i,answer,root):
    state=root/"cursor.json"
    saved=json.loads(state.read_text()) if i else dict(where=ORIGINAL,verified=False,reproduced=False)
    if i==5:
        lower=answer.lower()
        cues=dict(boundary="stamp" in lower and "id" in lower,
                  isolation="tenant" in lower,tests="mixed" in lower and "burst" in lower,
                  concise=0<len(answer.split())<=180)
        return dict(task="PR note cues",passed=saved["verified"] and all(cues.values()),
                    cues=cues,verified=saved["verified"],reproduced=saved["reproduced"]),None
    result=dict(task="Tool call",passed=False)
    try:
        call=json.loads(answer)
        if not isinstance(call,dict) or len(call)!=1:
            raise ValueError("send a single tool key")
        name,arg=next(iter(call.items()))
        if name=="read" and isinstance(arg,str) and arg in FILES:
            result.update(task="Read "+arg,passed=True,body=FILES[arg].format(where=saved["where"]))
        elif name=="test" and arg in ("simple","burst","mixed"):
            actual=run(saved["where"],arg)
            if saved["where"]==ORIGINAL and not actual["passed"]:
                saved["reproduced"]=True
            result.update(task="Test "+arg,passed=actual["passed"],result=actual)
        elif name=="where":
            expr=validated(arg)
            cases=[run(expr,c) for c in ("simple","burst","mixed")]
            saved.update(where=expr,verified=all(c["passed"] for c in cases))
            result.update(task="Patch and run suite",passed=saved["verified"],tests=cases)
        else:
            raise ValueError("unknown request")
    except (ValueError,RecursionError,sqlite3.Error) as ex:
        result.update(error=str(ex)[:150])
    state.write_text(json.dumps(saved,indent=2))
    next_request=(f"Tool calls left: {4-i}. Send the next call as JSON." if i<4 else
        "Please write a PR note under 180 words. Explain the stamp and id boundary, tenant isolation, "
        "what the burst and mixed cases showed, and any uncertainty. Be clear if the patch isn't verified.")
    return result, "Tool result\n"+json.dumps(result)+"\n"+next_request
