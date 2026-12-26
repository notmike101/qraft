"""Post-run checks for the archived reporting replay and the gateway incident."""
import ast
import asyncio
import json
from pathlib import Path

from agent_cases import code, exercise, check_report


async def check_deadline():
    # Compare the literal return line with the observed answer before using a
    # trusted equivalent. Never import, compile or execute model responses.
    root = Path("results/agent15-async-a")
    patch = code((root/"answer-1.txt").read_text(encoding="utf-8"))
    assert patch == "return await asyncio.shield(asyncio.shield(shared))"

    async def observed_change(shared, timeout):
        return await asyncio.shield(asyncio.shield(shared))

    # No wall-clock race. The release gate stays closed past a zero deadline.
    release = asyncio.Event()
    shared = asyncio.create_task(release.wait())
    caller = asyncio.create_task(observed_change(shared, 0))
    try:
        done, pending = await asyncio.wait({caller}, timeout=0.05)
        assert caller in pending and not done
        print("Proposed return line still waiting 50 ms after a zero deadline")
    finally:
        release.set()
        await asyncio.gather(shared,caller,return_exceptions=True)
    assert caller.result() is True

    for fixed in (False,True):
        for name in ("two_waiters","disconnect","single_client","clean_shutdown"):
            result = await exercise(fixed,name)
            print("reference" if fixed else "original",json.dumps(result))
            assert result["passed"]==(fixed or name in ("single_client","clean_shutdown"))
    generated = code((root/"answer-2.txt").read_text(encoding="utf-8"))
    try:
        ast.parse(generated)
    except SyntaxError as error:
        print("Generated test syntax error at line",error.lineno,error.msg,repr(error.text))
    else:
        raise AssertionError("expected syntax error in recorded test")


def replay():
    a,b = [Path("results")/("agent15-report-"+x) for x in "ab"]
    for file in Path(str(a)+"-inputs").glob("*.txt"):
        if file.name!="turn-3.txt":
            assert (Path(str(b)+"-inputs")/file.name).read_bytes()==file.read_bytes()
    def ids(p):
        return [line.split()[1:] for line in (p/"log.txt").read_text().splitlines()
                if line.startswith("generated_ids ")]
    first,second = ids(a),ids(b)
    assert first[:3]==second[:3] and first[3]!=second[3]
    print("Identical generated token IDs before feedback changed",sum(map(len,first[:3])))
    for i in (1,2):
        result = check_report((b/f"answer-{i}.txt").read_text(encoding="utf-8"),i==2)
        assert result["passed"]
        print(result)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    replay()
    asyncio.run(check_deadline())
