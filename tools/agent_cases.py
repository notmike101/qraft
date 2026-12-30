"""Local tool responses and deterministic scoring. Never run model code or open a generated path."""
import ast
import inspect
import json
import math
import operator as op
import re


def code(text):
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```",text,re.S)
    return (blocks[0] if len(blocks)==1 else text).strip()


def read_request(text, expected):
    try:
        return json.loads(text)==expected
    except (ValueError,RecursionError):
        return False


# Interpret only the scalar operations needed for the reporting helper. Values
# are small numbers, row dicts and one-pass streams supplied by the harness.
class ReturnValue(Exception):
    pass


class ContinueLoop(Exception):
    pass


class Formula:
    ops = {ast.Add:op.add,ast.Sub:op.sub,ast.Mult:op.mul,ast.Div:op.truediv,
           ast.Gt:op.gt,ast.GtE:op.ge,ast.Lt:op.lt,ast.LtE:op.le,ast.Eq:op.eq,
           ast.NotEq:op.ne,ast.Is:op.is_,ast.IsNot:op.is_not,ast.In:lambda a,b:a in b,ast.NotIn:lambda a,b:a not in b}

    def __init__(self, text, name="pooled"):
        tree = ast.parse(text)
        if len(list(ast.walk(tree)))>300:
            raise ValueError("function too large")
        fn, = tree.body
        if not isinstance(fn,ast.FunctionDef) or fn.name!=name or fn.decorator_list or ast.unparse(fn.args)!="rows":
            raise ValueError(f"expected def {name}(rows)")
        self.body = fn.body

    def tick(self):
        self.budget -= 1
        if self.budget<0:
            raise ValueError("operation limit")

    def combine(self, kind, a, b):
        if kind in (ast.Mult,ast.Div,ast.Add,ast.Sub):
            if not all(type(x) in (int,float) and abs(x)<1e16 for x in (a,b)):
                raise ValueError("expected finite scalars")
        return self.ops[kind](a,b)

    def expr(self, x):
        self.tick()
        ev = self.expr
        if isinstance(x,ast.Constant):
            return x.value
        if isinstance(x,ast.Name):
            return self.env[x.id]
        if isinstance(x,ast.Subscript):
            return ev(x.value)[ev(x.slice)]
        if isinstance(x,ast.BinOp):
            return self.combine(type(x.op),ev(x.left),ev(x.right))
        if isinstance(x,ast.Compare):
            a = ev(x.left)
            for kind, rhs in zip(x.ops,x.comparators):
                b = ev(rhs)
                if not self.combine(type(kind),a,b):
                    return False
                a = b
            return True
        if isinstance(x,ast.BoolOp):
            for item in x.values:
                v = ev(item)
                if bool(v)==isinstance(x.op,ast.Or):
                    break
            return v
        if isinstance(x,ast.UnaryOp) and isinstance(x.op,ast.Not):
            return not ev(x.operand)
        if isinstance(x,ast.IfExp):
            return ev(x.body if ev(x.test) else x.orelse)
        if isinstance(x,ast.Call) and not x.keywords:
            args = [ev(a) for a in x.args]
            if isinstance(x.func,ast.Attribute) and x.func.attr=="get":
                return dict.get(ev(x.func.value),*args)
            if isinstance(x.func,ast.Name) and x.func.id in ("int","float"):
                return {"int":int,"float":float}[x.func.id](*args)
        raise ValueError("unsupported expression "+type(x).__name__)

    def block(self, statements):
        for x in statements:
            self.tick()
            if isinstance(x,ast.Assign) and all(isinstance(t,ast.Name) for t in x.targets):
                value = self.expr(x.value)
                for t in x.targets:
                    self.env[t.id] = value
            elif isinstance(x,ast.AugAssign) and isinstance(x.target,ast.Name):
                k = x.target.id
                self.env[k] = self.combine(type(x.op),self.env[k],self.expr(x.value))
            elif isinstance(x,ast.For) and isinstance(x.target,ast.Name) and not x.orelse:
                for row in self.expr(x.iter):
                    self.tick()
                    self.env[x.target.id] = row
                    try:
                        self.block(x.body)
                    except ContinueLoop:
                        continue
            elif isinstance(x,ast.Continue):
                raise ContinueLoop()
            elif isinstance(x,ast.If):
                self.block(x.body if self.expr(x.test) else x.orelse)
            elif isinstance(x,ast.Return):
                raise ReturnValue(self.expr(x.value))
            elif isinstance(x,ast.Expr) and isinstance(x.value,ast.Constant):
                continue
            else:
                raise ValueError("unsupported statement "+type(x).__name__)

    def __call__(self, rows):
        self.env, self.budget = {"rows":iter(rows)},5000
        try:
            self.block(self.body)
        except ReturnValue as result:
            return result.args[0]
        raise ValueError("no return")


def check_report(answer, extended):
    fixtures = [
        ("empty",[],0),("no intervals",[(0,25),(1,10)],0),
        ("bad durations",[(50,0),(100,-1)],0),("normal",[(11,50)],200),
        ("weighting",[(51,100),(6,400)],110),
        ("mixed",[(0,2),(1,40),(8,0),(4,-12),(6,20)],250),
        ("fractional",[(3,12.5),(10,37.5)],220),
    ]
    cases = [(label,[dict(visible=v,ms=m) for v,m in pairs],want) for label,pairs,want in fixtures]
    if extended:
        cases += [("partial",[{},dict(visible=5),dict(ms=3),dict(visible=7,ms=20)],300),
                  ("nulls",[dict(visible=None,ms=5),dict(visible=4,ms=None)],0)]
    failures = []
    try:
        fn = Formula(code(answer))
        for label, rows, expected in cases:
            actual = fn(rows)
            if type(actual) not in (float,int) or not math.isclose(actual,expected,abs_tol=1e-8):
                failures.append(f"{label} expected {expected}, got {str(actual)[:100]}")
    except Exception as e:
        failures.append(f"{type(e).__name__} {str(e)[:160]}")
    return dict(task="extended patch" if extended else "patch",passed=not failures,
                tests=len(cases),failures=failures)


def report(i,answer):
    if i==0:
        from spec_report import pooled
        ok = read_request(answer,dict(tool="read",path="tools/spec_report.py",symbol="pooled"))
        response = "read succeeded" if ok else "Invalid tool request. I pulled the function manually for you."
        try:
            pooled([])
        except ZeroDivisionError as e:
            response += "\n"+inspect.getsource(pooled)+"\nRepro: pooled([]) -> "+type(e).__name__+": "+str(e)
        else:
            raise AssertionError("source changed, expected original crash")
        return dict(task="read helper",passed=ok),response+"""
Can you patch this? We measure from first token to last so a one-token answer has no interval.
Skip rows with fewer than two visible tokens or a nonpositive duration, and return 0.0 when
nothing is usable. Keep the pooled rate in tokens/sec. Rows contain numeric visible and ms.
Send the complete replacement def pooled(rows) in one python fence. The patch tester accepts
a simple for loop, scalar variables, arithmetic, dict indexing or get, if, continue and return.
No imports, tuple assignment, comprehensions or other functions."""
    if i<3:
        verdict = check_report(answer,i==2)
        response = "Patch tester\n"+json.dumps(verdict)
        if i==1:
            return verdict,response+"""
One more thing. We also ingest partial results when a GPU job is interrupted. Ignore rows
where either field is missing or None. Fix any failing checks above, too. Give me the
complete replacement function again in the same format, keeping the earlier constraints."""
        return verdict,response+"""
Before I merge, walk me through the math in plain English. In the report I have 101 visible
tokens in 500 ms, 11 in 500 ms, and a single token in 300 ms. What number should the UI show?
Explain why and what happens to first-token latency. Also tell me what the CI input constraint
from my initial message means for this implementation."""
    rules = dict(rate=r"\b110(?:\.0+)?\b",intervals=r"interval|gaps?|minus one|[-−]\s*1\b",
                 latency=r"TTFT|time.to.first|first.token (?:delay|latency|time)",
                 iterator=r"iterat|single.pass|one.pass|rewind|only once|streaming|generator")
    checks = {k:bool(re.search(p,answer,re.I)) for k,p in rules.items()}
    return dict(task="explanation cues",checks=checks,passed=all(checks.values())),None


def followup(case,i,answer,root):
    if case in ("batch","mail"):
        from holdout import feedback
        return feedback(case,i,answer)
    if case=="wheels":
        from wheels_case import feedback
        return feedback(i,answer)
    if case=="pytest":
        from pytest_case import feedback
        return feedback(i,answer)
    if case=="hot":
        from hot_case import feedback
        return feedback(i,answer)
    if case in ("ledger","rollout"):
        from tickets30 import feedback
        return feedback(case,i,answer,root)
    if case=="transfers":
        from transfers_case import feedback
        return feedback(i,answer)
    if case=="retry":
        from retry_case import feedback
        return feedback(i,answer,root)
    if case=="cursor":
        from cursor_case import feedback
        return feedback(i,answer,root)
    if case=="archive":
        from archive_case import feedback
        return feedback(i,answer,preview=(root/"preview-v2.txt").is_file())
    if case=="reopen":
        from reopen_case import feedback
        return feedback(i,answer)
    if case=="invoices":
        from import_case import feedback
        return feedback(i,answer)
    if case=="release":
        from release_case import feedback
        return feedback(i,answer)
    if case=="cache":
        return cache_feedback(i,answer,root)
    if case=="report":
        return report(i,answer)
    return service_feedback(i,answer,root)



async def exercise(shielded, case):
    """Run trusted implementations only. The Event prevents completion until the test releases it."""
    import asyncio
    release = asyncio.Event()

    async def upstream():
        await release.wait()
        return "payload"

    async def wait_for_reply(shared, timeout):
        return await asyncio.wait_for(asyncio.shield(shared) if shielded else shared, timeout)

    async def observe(task):
        try:
            return await task
        except (asyncio.CancelledError,TimeoutError) as exc:
            return type(exc).__name__

    shared = asyncio.create_task(upstream())
    desktop = asyncio.create_task(wait_for_reply(shared,None))
    await asyncio.sleep(0)
    result = {}
    if case=="two_waiters":
        result["mobile"] = await observe(asyncio.create_task(wait_for_reply(shared,0.005)))
    if case=="disconnect":
        mobile = asyncio.create_task(wait_for_reply(shared,None))
        await asyncio.sleep(0)
        mobile.cancel()
        result["mobile"] = await observe(mobile)
    if case=="clean_shutdown":
        shared.cancel()
    release.set()
    result["desktop"] = await observe(desktop)
    result["upstream_cancelled"] = shared.cancelled()
    result["case"] = case
    result["passed"] = (result["desktop"] == ("CancelledError" if case=="clean_shutdown" else "payload")
                        and shared.cancelled()==(case=="clean_shutdown")
                        and result.get("mobile")=={"two_waiters":"TimeoutError","disconnect":"CancelledError"}.get(case))
    return result


def recognized_patch(answer):
    # Map the recognized AST to a trusted fixture. Never eval the answer.
    target = "return await asyncio.wait_for(asyncio.shield(shared), timeout)"
    try:
        tree = ast.parse(code(answer))
        if len(tree.body)==1 and isinstance(tree.body[0],ast.AsyncFunctionDef):
            fn = tree.body[0]
            if fn.name!="wait_for_reply" or ast.unparse(fn.args)!="shared, timeout" or fn.decorator_list or fn.returns:
                return False
            tree = fn
        forms = (target,target.replace(", timeout)",", timeout=timeout)"))
        return any(ast.dump(ast.Module(body=tree.body,type_ignores=[]))==ast.dump(ast.parse(form)) for form in forms)
    except (ValueError,SyntaxError,RecursionError):
        return False


def service_feedback(i,answer,root):
    import asyncio
    if i==0:
        choices = ("two_waiters","single_client","clean_shutdown")
        chosen = next((c for c in choices if read_request(answer,dict(tool="test",case=c))),None)
        result = asyncio.run(exercise(False,chosen)) if chosen else None
        verdict = dict(task="reproduce incident",passed=chosen=="two_waiters" and not result["passed"],result=result)
        return verdict,"Test runner returned "+json.dumps(result)+"""
Can you fix this in the gateway? Keep the signature and timeout behavior. No retry, no extra
upstream jobs, no changes to shutdown. The patch tool only replaces the return line. Send
the replacement return statement in a single python code fence using the existing import.
I'll run that against timeout, disconnect, normal completion and shutdown."""
    if i==1:
        matched = recognized_patch(answer)
        checks = [asyncio.run(exercise(True,c)) for c in
                  ("two_waiters","disconnect","single_client","clean_shutdown")] if matched else []
        verdict = dict(task="gateway patch",passed=matched and all(t["passed"] for t in checks),
                       recognized=matched,checks=checks)
        return verdict,("Patch runner returned "+json.dumps(verdict)+"""
Please write the regression test I'd put in tests/test_gateway.py using unittest.IsolatedAsyncioTestCase
and from gateway.requests import wait_for_reply. Don't rely on arbitrary sleeps to order things.
Exercise a real deadline while the second caller waits, prove the underlying task is still live,
then let it finish and check the result. Include cleanup so a failure doesn't leak tasks. Send
the whole test module in one Python fence and explain what it catches.""")
    if i==2:
        try:
            tree = ast.parse(code(answer))
            names = {n.attr for n in ast.walk(tree) if isinstance(n,ast.Attribute)}
            names |= {n.id for n in ast.walk(tree) if isinstance(n,ast.Name)}
            calls = [ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n,ast.Call)]
            cues = dict(test="IsolatedAsyncioTestCase" in names,
                        event="Event" in names and "set" in names,
                        both=sum(c.split(".")[-1]=="wait_for_reply" for c in calls)>=2,
                        timeout="TimeoutError" in names and "assertRaises" in names,
                        live=bool(names & {"done","cancelled"}),
                        payload="assertEqual" in names,
                        cleanup="addAsyncCleanup" in names or "addCleanup" in names or
                        any(isinstance(n,ast.Try) and n.finalbody for n in ast.walk(tree)))
        except (ValueError,SyntaxError,RecursionError):
            cues = {"parses":False}
        verdict = dict(task="test source cues",passed=all(cues.values()),checks=cues)
        return verdict,"Static checks only, generated test was not run. "+json.dumps(cues)+"""
Now give me the PR review I'd send to the team. Why does the old implementation fail?
Name the relevant asyncio source file and functions. Address the operations concern from my
initial message, including what we called it, and how to avoid orphaned work when everyone disconnects.
Please distinguish what we actually verified from remaining risks."""
    cues = {k:bool(re.search(pattern,answer,re.I)) for k,pattern in {
        "source":r"tasks\.py","timeout":r"wait_for","shield":r"shield",
        "initial_requirement":r"drain deadline","owner":r"cancel","lifetime":r"reference|registry|owner|cleanup"}.items()}
    return dict(task="review cues",passed=all(cues.values()),checks=cues),None

def cache_feedback(i,answer,root):
    from pathlib import Path
    # All paths are owned by the harness. No model-provided commands run.
    if i==0:
        rules = {"source":r"residency\.cuh","selection":r"lookupBank|routeBlock|blockRoute|selectRoutes",
                 "fetch":r"loadPackedBank|fillBank","eviction":r"heat|evict|replacement",
                 "protection":r"\bkeep\b|keepExperts|protected"}
        text = Path("results/v14-cache.txt").read_text()
        question = """Here's what I got from the cache audit, in bytes per process. For v14 process A,
how many misses did we get? How much data in decimal GB came from demand loads versus initial
relocation? Does this justify loading fewer experts up front? I care about the time until I see
the first token and how fast it keeps printing. Please separate those."""
    elif i==1:
        rules = {"misses":r"\b952\b","demand_GB":r"\b(?:1\.99[89]\d*|2(?:\.0+)?)\s*GB",
                 "relocation_GB":r"4\.6(?:1\d*|2)?\s*GB","phase":r"TTFT|first.token",
                 "generation":r"decode|generation|steady.state"}
        trace = Path("profiles/v14-traces.txt").read_text()
        text = trace[trace.index("v14-serving"):trace.index("v12-tuned")]
        text += Path("results/v14-cost.txt").read_text()
        question = """I pulled the Nsight Systems summary for four rounds, plus the cost report for the
unprofiled runs. A teammate says deleting every cache kernel gets us to the target. Is that
plausible? Show the per-round gap and an optimistic bound from this trace. Flag any assumptions
that might make those numbers misleading."""
    else:
        rules = {"gap_ms":r"5\.1(?:4\d*)?\s*(?:ms|milliseconds)","cache_ms":r"(?:3\.87|0\.96|0\.97)",
                 "trace_limit":r"overlap|four.round|4.round|short (?:sample|window|trace)|summed",
                 "target":r"305"}
        text = Path("results/v14-reuse.txt").read_text()
        question = """Okay. Given this reuse report, write a short engineering handoff for the next person.
Pick one change worth prototyping. Explain the affected files, what might go wrong after a sudden
topic change, and how to decide whether we ship it. Include the rollback build I mentioned at the start.
Please be specific about what was measured versus what still needs an experiment."""
        if i==3:
            rules = {"rollback":r"v4-slim","code":r"\.cuh|\.cu\b","correctness":r"token IDs|logits|exact|correctness",
                     "shift":r"shift|chang|topic|cold","measurement":r"tok/s|tokens/s|throughput|TTFT"}
    cues = {k:bool(re.search(pattern,answer,re.I)) for k,pattern in rules.items()}
    verdict = dict(task=["cache trace","traffic analysis","speed bound","handoff"][i]+" cues",
                   passed=all(cues.values()),checks=cues)
    return verdict, None if i==3 else (text+"\n"+question)
