"""Verify and summarize the fixed v57 replay and the actual cache review opening."""
import csv
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from statistics import median
import sys

from check57 import EXE
from compare16 import process, signatures
from compare18 import compare
from heapq import merge
from reply55 import target_rounds, union

B = Path("benchmarks")
FIXED = "v58-fixed-reference"
AGENT = "agent57-cache-base58"
TRACE = Path("profiles/v58-opening")
WIDTHS = [1, 2, 3, 4, 6, 8]


def read(path):
    with path.open(encoding="utf-8-sig") as src:
        return list(csv.DictReader(src))


def write(name, rows):
    assert rows
    with (B / f"v58-{name}.csv").open("w", newline="", encoding="utf-8") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tokens(line):
    return digest(" ".join(line.split()[1:]).encode())


REFERENCES = (("v4-v57-live-packed-a", FIXED), ("agent57-cache-packed", AGENT))


def controls(pairs=REFERENCES):
    rows = []
    for old, name in pairs:
        agent = old.startswith("agent")
        trial = old in (FIXED, AGENT)
        prior, ref = process(old)
        root, meta = process(name)
        compare([old, name], agent=agent, ignore=("--shape-q8",), draft_rows={old: 26624, name: 26624})
        assert ref["sha256"] == EXE
        if not trial:
            assert meta["sha256"] == EXE
        args = ref["args"][1:]
        if agent:
            report = json.loads((root / "agent.json").read_bytes())
            assert report["input_tokens"] == 192574 and report["source_files"] == 74
            turns = read(root / "turns.csv")
            assert int(turns[-1]["occupied"]) == 199194
            for a, b in zip(turns, read(prior / "turns.csv"), strict=True):
                assert all(a[k] == b[k] for k in "turn task passed input added cached occupied visible eos".split())
            args[args.index("--agent-session")+1] = str(Path("results", name+"-inputs"))
        else:
            assert args == json.loads((B / "v57-args.json").read_bytes())
        actual = meta["args"][1:]
        enabled = trial and "--shape-q8" in actual
        if enabled:
            actual.remove("--shape-q8")
        assert args == actual
        assert signatures(root,"shape_q8=") == (["shape_q8=1"] if enabled else [])
        for key in ("widths_123468 ", "expert_cache ", "bank_steps=", "kv_misses=", "cached="):
            assert signatures(root, key) == signatures(prior, key)
        rows.extend(request_rows(name, root, meta, agent, enabled))
    return rows


def request_rows(name, root, meta, agent, enabled):
    """Parse a process that has already passed the calling experiment's checks."""
    rows = []
    log = (root/"log.txt").read_text(encoding="utf-8")
    runs = [dict(re.findall(r"(\w+)=([\d.]+)", line)) for line in signatures(root, "run=")]
    load = float(re.search(r"diagnostic=fresh load_ms=([\d.]+)", log)[1])
    pre = float(re.search(r"^prefill_ms=([\d.]+)", log, re.M)[1])
    mapped = re.search(r"map_tokenizer_ms=([\d.]+)", log)
    tokenization = re.search(r"(?:agent|fixed)_tokens=.*?tokenize_ms=([\d.]+)", log)
    ids = signatures(root, "generated_ids ")
    times = signatures(root, "visible_ms ")
    cache = signatures(root, "cached=")
    links = signatures(root, "bank_steps=")
    kv = signatures(root, "kv_misses=")
    for i, (run, out, stamps, history, bank, pages) in enumerate(zip(
            runs, ids, times, cache, links, kv, strict=True)):
        assert int(run["seed"]) == 16 + i
        entry = dict(re.findall(r"(\w+)=(\d+)", " ".join([history, bank, pages])))
        ms = [float(a) for a in stamps.split()[1:]]
        assert len(ms) == int(run["visible"]) == len(out.split())-1
        assert ms == sorted(ms) and abs(ms[0]-float(run["ttft_ms"])) < .001
        assert int(run["free"]) >= 640 * 2**20
        gaps = sorted(b-a for a,b in zip(ms,ms[1:]))
        worst = max((b-a for a,b in zip(ms,ms[64:])), default=None)
        rows.append(dict(label=name, shape_q8=int(enabled),
                         pid=meta["pid"], map_tokenizer_ms=mapped[1] if not i and mapped else "",
                         p50_ms=round(median(gaps),5), p95_ms=round(gaps[(95*len(gaps)-1)//100],5),
                         min64_tps=round(64000/worst,5) if worst is not None else "", case="agent" if agent else "fixed", seed=run["seed"],
                         load_ms=load if not i else "", prefill_ms=pre if not i else "",
                         tokenize_ms=tokenization[1] if not i and tokenization else "",
                         process_s=meta["wall"] if not i else "", cached=entry["cached"],
                         evaluated=entry["evaluated"], visible=len(ms), eos=run["eos"],
                         ttft_ms=ms[0], last_ms=ms[-1], rounds=run["rounds"],
                         proposals=run["proposals"], accepted=run["accepted"],
                         rollbacks=run["rollbacks"], free=run["free"],
                         expert_bytes=entry["link_bytes"], kv_bytes=entry["kv_link_bytes"],
                         output_ids_sha256=tokens(out), binary_sha256=meta["sha256"]))
    return rows


def metadata(db):
    root, control = process(AGENT)
    identity = json.loads(TRACE.with_suffix(".hash").read_text(encoding="utf-8-sig"))
    binary = Path(identity["Path"])
    assert digest(binary.read_bytes()) == identity["Hash"].lower() == control["sha256"] == EXE
    command, = db.execute("SELECT value FROM META_DATA_CAPTURE WHERE name='PROCESS_0:COMMAND'").fetchone()
    assert binary.name in command
    opts = control["args"][1:]
    opts[opts.index("--runs")+1] = "1"
    assert opts == json.loads(TRACE.with_suffix(".args").read_text(encoding="utf-8-sig"))
    streams = [r[0] for r in db.execute("""SELECT s.value FROM ProcessStreams p JOIN StringIds s
             ON s.id=p.contentId WHERE length(s.value)>0""")]
    log, = [s for s in streams if "agent_done=0" in s]
    output, = [s for s in streams if s != log]
    assert (root/"out.txt").read_text(encoding="utf-8").startswith(output) and len(output) > 1000
    assert "agent_tokens=192574 cap=200960 reserve=8192" in log
    assert "cached=0 evaluated=192574" in log and "agent_done=0 occupied=194110 frontier=194109" in log
    assert signatures(root, "generated_ids ")[0] in log
    assert signatures(root, "widths_123468 ")[0] in log
    assert "run=0 seed=16 visible=1536 eos=0" in log
    return log


def intervals(db, start, end):
    """Disjoint wall-time bands inside an NVTX sweep. Times in ns."""
    kernels = list(db.execute("""SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL
        WHERE start>=? AND end<=? ORDER BY start""", (start,end)))
    copies = list(db.execute("""SELECT start,end,copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE start>=? AND end<=? ORDER BY start""",(start,end)))
    h2d = [r for r in copies if r[2]==1]
    busy = union(kernels)
    total = union(merge(kernels,copies))
    combined = union(merge(kernels,h2d))
    gather, = db.execute("""SELECT end-start FROM NVTX_EVENTS WHERE text='parallel ngram gather'
        AND start>=? AND end<=?""",(start,end)).fetchone()
    return dict(busy_ns=busy,h2d_overlap_ns=busy+union(h2d)-combined,
                h2d_outside_ns=combined-busy,other_copy_only_ns=total-combined,
                neither_ns=end-start-total,host_gather_ns=gather)


def graph_kernels(db):
    """Identify width by the final candidates grid. Count overlapping nodes separately."""
    return [dict(width=w,kernel=name,calls=count,summed_ns=ns) for w,name,count,ns in db.execute("""
        WITH widths AS (
          SELECT DISTINCT graphId,gridY FROM CUPTI_ACTIVITY_KIND_KERNEL k
          JOIN StringIds s ON k.shortName=s.id WHERE s.value='candidates' AND graphId IS NOT NULL
        )
        SELECT w.gridY,s.value,count(*),sum(k.end-k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN widths w ON k.graphId=w.graphId JOIN StringIds s ON k.shortName=s.id
        GROUP BY 1,2 ORDER BY 1,4 DESC""")]


def sweeps(db, log):
    ranges = list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='prefill layer sweep' ORDER BY start"))
    stages = re.findall(r"future_sweep pos=(\d+) chunks=(\d+)", log)
    assert len(stages) == len(ranges) and stages
    rows, shapes = [], []
    for (start, end), (pos, count) in zip(ranges, stages):
        cost = list(db.execute("""SELECT s.value,k.gridX,k.gridY,k.gridZ,k.blockX,
             count(*),sum(k.end-k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k
             JOIN StringIds s ON k.shortName=s.id WHERE k.start>=? AND k.end<=?
             GROUP BY 1,2,3,4,5 ORDER BY 7 DESC""", (start,end)))
        assert cost and all(r[-1] > 0 for r in cost)
        for name, gx, gy, gz, block, calls, ns in cost:
            shapes.append(dict(start_token=pos,kernel=name,grid_x=gx,grid_y=gy,grid_z=gz,
                               block_x=block,calls=calls,elapsed_ns=ns))
        copies = list(db.execute("""SELECT copyKind,count(*),sum(bytes),sum(end-start)
                FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start>=? AND end<=? GROUP BY 1""",(start,end)))
        bykind = {k:(n,b,ns) for k,n,b,ns in copies}
        assert 1 in bykind and 8 in bykind
        rows.append(dict(start_token=pos,chunks=count,span_ns=end-start,
                         calls=sum(r[-2] for r in cost),summed_ns=sum(r[-1] for r in cost),
                         h2d_copies=bykind[1][0],h2d_bytes=bykind[1][1],h2d_ns=bykind[1][2],
                         d2d_copies=bykind[8][0],d2d_bytes=bykind[8][1],d2d_ns=bykind[8][2],
                         **intervals(db,start,end)))
    return rows, shapes


def targets(db, log):
    ranges = list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='target verify' ORDER BY start"))
    assert len(ranges)==851
    calls = list(db.execute("""SELECT start,end FROM CUPTI_ACTIVITY_KIND_RUNTIME
            JOIN StringIds ON nameId=id WHERE value LIKE 'cudaGraphLaunch%' AND start>=? ORDER BY start""",
                            (ranges[0][0],)))
    kernels = list(db.execute("""SELECT k.start,k.end,s.value,k.graphId,k.gridY
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
            WHERE k.start>=? ORDER BY k.start""",(ranges[0][0],)))
    slots = int(re.search(r"expert_cache .*?capacity=(\d+)", log)[1])
    return [dict(**row, slots=slots) for row in target_rounds(ranges, calls, kernels)]

def check_controls():
    data = read(B/"v58-controls.csv")
    assert len(data)==10
    fixed = [r for r in read(B/"coding150k.csv") if r["build"]=="v57" and r["start"]=="A"]
    cache = [r for r in read(B/"sessions.csv") if r["session"]=="agent57-cache-packed"]
    for label, expected in (("fixed", fixed), ("agent", cache)):
        group = [r for r in data if r["case"]==label]
        assert len(group)==(6 if label=="fixed" else 4)
        for i,(row,ref) in enumerate(zip(group, expected, strict=True)):
            assert row["binary_sha256"] == EXE and int(row["seed"]) == i+16
            assert int(row["free"]) >= 640*2**20 and int(row["accepted"]) <= int(row["proposals"])
            assert all(row[k]==ref[k] for k in ("output_ids_sha256","visible","rounds","accepted","cached"))
            if label=="fixed":
                assert row["eos"]==ref["eos"] and row["proposals"]==ref["proposals"]
                assert row["expert_bytes"]==ref["link_bytes"] and row["kv_bytes"]==ref["kv_link_bytes"]
                assert int(row["evaluated"]) == (0 if i else 150000)
            else:
                assert bool(int(row["eos"])) == (ref["eos"]=="True")
                assert row["proposals"]==ref["proposed"]
                assert row["expert_bytes"]==ref["expert_bytes"] and row["kv_bytes"]==ref["kv_bytes"]
                assert int(row["evaluated"])+int(row["cached"])==int(ref["input"])
        speed = [1000*(int(r["visible"])-1)/(float(r["last_ms"])-float(r["ttft_ms"])) for r in group]
        total = sum(int(r["visible"])-1 for r in group)
        seconds = sum(float(r["last_ms"])-float(r["ttft_ms"]) for r in group)/1000
        print(label, "prefill s", float(group[0]["prefill_ms"])/1000,
              "pooled", round(total/seconds,3), "replies", [round(x,3) for x in speed])


def check_trace():
    stages = read(B/"v58-sweeps.csv")
    shapes = read(B/"v58-shapes.csv")
    replies = read(B/"v58-targets.csv")
    nodes = read(B/"v58-nodes.csv")
    for stage in stages:
        assert sum(int(stage[k+"_ns"]) for k in ("busy","h2d_outside","other_copy_only","neither"))==int(stage["span_ns"])
        assert int(stage["h2d_overlap_ns"])+int(stage["h2d_outside_ns"])==int(stage["h2d_ns"])
        assert all(int(v)>=0 for v in stage.values())
    assert [int(x["chunks"]) for x in stages]==[269,248,171,63]
    cursor, totals = 0, Counter()
    print("start tokens, duration s, kernel ms per chunk, kernel count, H2D GiB, D2D GiB")
    for stage in stages:
        assert int(stage["start_token"])==cursor
        part = [x for x in shapes if int(x["start_token"])==cursor]
        n = int(stage["chunks"])
        assert sum(int(x["calls"]) for x in part)==int(stage["calls"])
        assert sum(int(x["elapsed_ns"]) for x in part)==int(stage["summed_ns"])
        counts = Counter()
        for x in part:
            totals[x["kernel"]] += int(x["elapsed_ns"])
            counts[x["kernel"]] += int(x["calls"])
        assert counts["matrixExpert"] == 6*40*n and counts["staticPrompt"] == 40*n
        assert counts["combine"]==10*n
        print(cursor, round(int(stage["span_ns"])/1e9,3), round(int(stage["summed_ns"])/n/1e6,3),
              stage["calls"], *(round(int(stage[k+"_bytes"])/2**30,3) for k in ("h2d","d2d")))
        cursor += n*256
    assert cursor==192256 and {int(r["start_token"]) for r in shapes} == {int(r["start_token"]) for r in stages}
    print("kernel seconds and share of sum")
    for name, ns in totals.most_common(12):
        print(name,round(ns/1e9,3),round(100*ns/sum(totals.values()),2))
    assert [int(x["step"]) for x in replies] == list(range(851))
    assert len({r["slots"] for r in replies})==1
    assert all(0<int(r["busy_ns"])<=int(r["span_ns"])<=int(r["target_ns"]) and
               0<=int(r["gate_overlap_ns"])<=int(r["copy_ns"]) for r in replies)
    print("width, rounds, mean ms in target, GPU busy, expert gate, down, plane copies, overlap, page fill")
    for width, count in zip(WIDTHS,(269,392,78,48,48,16),strict=True):
        rows=[r for r in replies if int(r["width"])==width]
        graph = [r for r in nodes if int(r["width"])==width]
        assert sum(int(r["calls"]) for r in graph)==sum(int(r["nodes"]) for r in rows)
        assert sum(int(r["calls"]) for r in graph if r["kernel"]=="candidates")==count
        assert len(rows)==count
        print(width, count, *(round(sum(int(r[k+"_ns"]) for r in rows)/count/1e6,4)
               for k in ("target","busy","gate","down","copy","gate_overlap","fill")))


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["controls"], ["export"]):
        raise SystemExit("use assertions and optionally controls or export")
    if sys.argv[1:]:
        write("controls", controls())
    check_controls()
    if sys.argv[1:] == ["export"]:
        path = TRACE.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro"
        with closing(sqlite3.connect(path,uri=True)) as db:
            log = metadata(db)
            summary, shapes = sweeps(db, log)
            rounds = targets(db, log)
            graph = graph_kernels(db)
        write("sweeps", summary)
        write("shapes", shapes)
        write("targets", rounds)
        write("nodes", graph)
    if sys.argv[1:] != ["controls"]:
        check_trace()
