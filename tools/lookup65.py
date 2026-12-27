"""Screen lookup proposals using committed text. Publish only aggregate offline estimates."""
from collections import Counter, defaultdict, deque
import json
from pathlib import Path
import subprocess
import sys

from opening58 import B, WIDTHS, read, signatures, process, digest
from session59 import idle
from session65 import BINARY, NATIVE, DRAWS, save
from trials65 import validate
from replay62 import choices, tail_inputs


SOURCE = "agent65-cache-window65"
AUDIT = Path("results/v65-audit-agent")


def arguments():
    _,meta = process(SOURCE)
    assert digest(NATIVE.read_bytes())==BINARY==meta["sha256"]
    return [str(NATIVE),*meta["args"][1:],"--audit-draws",str(AUDIT/"draws.csv"),
            "--audit-choices",str(AUDIT/"proposals.bin")]


def capture():
    idle()
    validate(SOURCE,True,True)
    AUDIT.mkdir()
    args = arguments()
    with (AUDIT/"out.txt").open("xb") as out,(AUDIT/"log.txt").open("xb") as err:
        idle()
        child = subprocess.Popen(args,stdin=subprocess.PIPE,stdout=out,stderr=err)
        child.communicate(input=b"next\n"*3)
        (AUDIT/"identity.json").write_text(json.dumps(dict(args=args,pid=child.pid,
                    sha256=BINARY,reference=SOURCE,code=child.returncode)))
        assert child.returncode==0
    compare()


def compare():
    root,_ = process(SOURCE)
    out,meta = process(AUDIT.name)
    assert meta["args"]==arguments() and meta["sha256"]==BINARY
    assert (out/"out.txt").read_bytes()==(root/"out.txt").read_bytes()
    for key in ("generated_ids ","agent_done=","cached=","widths_123468 ","bank_steps=",
                "kv_misses=","expert_cache ","future_sweep ","sweep_space="):
        assert signatures(root,key)==signatures(out,key),key
    def runs(folder):
        for line in signatures(folder,"run="):
            r = dict(item.split("=") for item in line.split())
            assert int(r["free"])>=640*2**20
            yield tuple(r[k] for k in ("seed","visible","eos","rounds","proposals","accepted","rollbacks"))
    assert list(runs(root))==list(runs(out))
    assert (out/"draws.csv").read_bytes()==DRAWS.read_bytes()
    print("new proposal audit matches v65 including all target rounds")


def prompts(case):
    if case=="fixed":
        line, = signatures(Path("results/v65-window65"),"prompt_ids ")
        tokens = list(map(int,line.split()[1:]))
        assert len(tokens)==150000
        return [tokens]*6
    rows = subprocess.check_output(["build/shared65/history65.exe","results/agent57-cache-packed-inputs"])
    groups = [list(map(int,line.split())) for line in rows.splitlines()]
    assert list(map(len,groups))==[192574,606,747,752]
    return groups


class History:
    def __init__(self):
        self.tokens = []
        self.ends = defaultdict(lambda:deque(maxlen=32))

    def append(self,token):
        self.tokens.append(int(token))
        i = len(self.tokens)
        if i>=4:
            self.ends[tuple(self.tokens[-4:])].append(i)

    def proposal(self):
        # Use only the prefix through the anchor. A copied continuation
        # may end at the anchor. Do not extend it with unseen positions.
        x = self.tokens
        best,copy = 0,[]
        for j in reversed(self.ends.get(tuple(x[-4:]),())):
            if j==len(x):
                continue
            length = 4
            while length<min(j,32) and x[j-length-1]==x[-length-1]:
                length += 1
            if length>best:
                best,copy = length,x[j:j+7]
        return best,copy


def lookups(case,frames,inputs,all_text):
    seen = History()
    out = []
    for turn,prompt in enumerate(inputs):
        if case=="fixed" or not all_text:
            seen = History()
        if all_text:
            for token in prompt:
                seen.append(token)
        for token in frames["token"][frames["turn"]==turn]:
            seen.append(token)
            out.append(seen.proposal())
    assert len(out)==len(frames)
    return out


def screen(case):
    base = AUDIT if case=="agent" else Path("results/v62-audit-fixed")
    if case=="agent":
        compare()
    pack = choices(case,base=base)
    frames,audit,_,cap,_,_,hit,nxt = pack
    starts,normal,active,planned,_ = tail_inputs(case,pack,base)
    inputs = prompts(case)
    task_rows = [r for r in read(B/"v65-trials.csv") if r["case"]==case and int(r["route_window"])]
    labels = list(dict.fromkeys(r["label"] for r in task_rows))
    for label in labels:
        tokens = [list(map(int,line.split()[1:])) for line in signatures(Path("results")/label,"generated_ids ")]
        assert tokens==[frames["token"][frames["turn"]==i].tolist() for i in range(len(inputs))]
    for source in ("current_reply","full_history"):
        copies = lookups(case,frames,inputs,source=="full_history")
        for threshold,limit in [(0,0)]+[(n,w) for n in (4,8,12) for w in (4,8)]:
            for turn,first in enumerate(starts):
                size = int((starts[turn+1] if turn+1<len(starts) else len(frames))-first)
                end = size-int(size==cap)
                pos = rounds = skips = copied = proposed = accepted = matches = 0
                visits = Counter()
                last = -8
                while pos<end:
                    i = first+pos
                    switch = rounds>=16 and pos*2<rounds*5
                    room = pos+8<=cap
                    length,draft = copies[i]
                    bypass = switch and room and 1<=i-last<7 and planned[last,i-last]==1 and (
                        0<=audit[i,2]<.75 and pack[4][i,2]>.5)
                    if bypass:
                        w,m = 1,0
                        skips += 1
                    elif limit and room and length>=threshold and len(draft)+1>=limit:
                        # Choose the width before consulting the target.
                        w = limit
                        last = -8
                        copied += 1
                        m = 0
                        for k in range(w-1):
                            if draft[k]!=nxt[i,k]:
                                break
                            m += 1
                        matches += m
                    else:
                        w = int(active[i] if switch else normal[i]) if room else 1
                        last = i
                        m = int(hit[i,0])
                    n = min(w,m+1)
                    if not limit and case=="agent":
                        # Compare only after computing the baseline choice. Changed
                        # policies never consult the recorded live decisions.
                        assert (int(audit[i,12]),int(audit[i,13]))==(-2 if bypass else w,n)
                    visits[w] += 1
                    proposed += w-1
                    accepted += n-1
                    rounds += 1
                    pos += n
                assert pos==end
                yield dict(case=case,turn=turn,source=source,min_match=threshold,limit=limit,
                           rounds=rounds,proposed=proposed,accepted=accepted,skips=skips,
                           copied=copied,matches=matches,**{f"w{k}":visits[k] for k in WIDTHS})


def cost(rows):
    # Price the replay twice, using the measured width means of each
    # process. Restore the assumed draft cost for already-skipped width
    # one before crediting bypasses. Never use these costs to choose a draft.
    all_tasks = read(B/"v65-trials.csv")
    widths = read(B/"v65-rounds.csv")
    for case in ("agent","fixed"):
        labels = list(dict.fromkeys(r["label"] for r in all_tasks if r["case"]==case and int(r["route_window"])))
        assert len(labels)==2
        for label in labels:
            replies = [r for r in all_tasks if r["label"]==label]
            for turn,reply in enumerate(replies):
                raw = [r for r in widths if r["label"]==label and int(r["run"])==turn]
                cost_by_w = {int(r["width"]):(float(r["total_ms"])+(1.25*int(reply["skips"]) if r["width"]=="1" else 0))
                             /int(r["rounds"]) for r in raw if int(r["rounds"])}
                base = sum(float(r["total_ms"]) for r in raw)
                points = [r for r in rows if r["case"]==case and int(r["turn"])==turn]
                assert len(points)==14
                for r in points:
                    visits = {w:int(r[f"w{w}"]) for w in WIDTHS}
                    assert sum(visits.values())==int(r["rounds"])
                    assert sum((w-1)*k for w,k in visits.items())==int(r["proposed"])
                    assert int(r["accepted"])+int(r["rounds"])==int(reply["accepted"])+int(reply["rounds"])
                    assert int(r["matches"])<=max(0,int(r["limit"])-1)*int(r["copied"])
                    if not int(r["limit"]):
                        assert visits=={int(q["width"]):int(q["rounds"]) for q in raw}
                        assert all(int(r[k])==int(reply[k]) for k in ("skips","rounds","accepted"))
                    total = sum(cost_by_w[w]*k for w,k in visits.items() if k)-1.25*int(r["skips"])
                    if not int(r["limit"]):
                        assert abs(total-base)<.001
                    yield dict(label=label,turn=turn,source=r["source"],min_match=r["min_match"],
                               limit=r["limit"],base_ms=round(base,5),no_credit_ms=round(total,5),
                               saved_ms=round(base-total+1.25*int(r["copied"]),5))


def check():
    # At a repeat the continuation must be bounded by the anchor and
    # independent of all tokens appended after the decision.
    prefix = History()
    for token in [7,8,9,10]:
        prefix.append(token)
    assert prefix.proposal()==(0,[])
    for token in [11,7,8,9,10]:
        prefix.append(token)
    snapshot = prefix.proposal()
    prefix.append(111)
    assert snapshot==(4,[11,7,8,9,10])
    rows = read(B/"v65-lookup.csv")
    assert len(rows)==140
    for task,turns in (("agent",4),("fixed",6)):
        assert {(int(r["turn"]),r["source"],int(r["min_match"]),int(r["limit"]))
                for r in rows if r["case"]==task}=={
            (t,s,n,w) for t in range(turns) for s in ("full_history","current_reply")
            for n,w in [(0,0)]+[(n,w) for n in (4,8,12) for w in (4,8)]}
    prices = list(cost(rows))
    assert [{k:str(v) for k,v in r.items()} for r in prices]==read(B/"v65-lookup-cost.csv")
    data = defaultdict(Counter)
    for r in prices:
        key = r["source"],r["min_match"],r["limit"]
        data[key][r["label"]] += r["saved_ms"]
    for key,totals in data.items():
        print(*key,{k:round(v,2) for k,v in totals.items()})


if __name__=="__main__":
    if __debug__ and sys.argv[1:]==["capture"]:
        capture()
        sys.exit()
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("run with assertions enabled")
    if sys.argv[1:]:
        save("lookup",[r for task in ("agent","fixed") for r in screen(task)])
        save("lookup-cost",list(cost(read(B/"v65-lookup.csv"))))
    check()
