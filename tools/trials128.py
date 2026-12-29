"""Validate the aging diagnostic and four independent reviews in opposite orders."""
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

from compare16 import process, signatures
from compare18 import compare
from clocks68 import samples, summarize
from demand21 import read_routes
import intersect126
from isa128 import BINARY, check as check_isa
from opening58 import B, digest, read, request_rows
from tiles94 import save
from trials58 import hardware

LABELS = ["agent117-cache-"+s for s in ("audit128","age128","keep128","keep128b","age128b")]
ENABLED = (True,True,False,False,True)
RUNS = [(label,True,on) for label,on in zip(LABELS[1:],ENABLED[1:])]


def expected(on):
    slots = intersect126.table("placement")
    policy = "row_once" if on else "control"
    rows = [r for r in read(B/"v127-retention.csv") if r["policy"]==policy]
    assert len(rows)==len(slots)==160
    counts = [[0,0] for _ in range(4)]
    for slot,r in zip(slots,rows):
        assert int(r["layer"])==slot["layer"] and int(r["turn"])==slot["turn"]
        n = int(r["input_fills"])+int(r["verify_fills"])
        t = slot["turn"]
        counts[t][0]+=n
        counts[t][1]+=n*slot["expert_bytes"]
    return rows,counts


def verify(index,proof=None):
    label = LABELS[index]
    enabled = ENABLED[index]
    root,meta = process(label)
    ref,old = process(intersect126.SOURCE)
    assert meta["sha256"]==BINARY
    args = meta["args"][1:]
    extra = []
    if enabled:
        extra.append("--row-aging")
        args.remove("--row-aging")
    if index==0:
        routes = Path("results")/(label+"-routes.bin")
        draws = Path("results")/(label+"-draws.csv")
        audit = ["--audit-draws",str(draws),"--audit-experts",str(routes)]
        i = args.index("--audit-draws")
        assert args[i:i+4]==audit
        del args[i:i+4]
        extra.extend(audit)
        assert digest(draws.read_bytes())==digest(intersect126.DRAWS.read_bytes())
    pos = args.index("--agent-session")+1
    args[pos] = old["args"][1:][pos]
    assert args==old["args"][1:]
    compare([intersect126.SOURCE,label],True,extra,draft_rows={intersect126.SOURCE:26624,label:26624})
    prev,data = [json.loads((path/"agent.json").read_bytes()) for path in (ref,root)]
    assert data["row_aging"]==enabled and data["expert_capacity"]==8243 and data["protected_per_layer"]==0
    assert data["input_tokens"]==192574 and data["turns"][-1]["occupied"]==199194
    assert data["source_files"]==74 and data["min_reported_free_MiB"]>=640
    layers,counts = expected(enabled)
    if index==0:
        import numpy as np
        hashes = []
        def replay(path,folder,case):
            ordered = hashlib.sha256()
            result = read_routes(path,(folder/"log.txt").read_text(),case,protected=0,ordered=ordered)
            hashes.append(ordered.hexdigest())
            return result
        seq,cap,cost,budget,observed,p,h = replay(routes,root,data)
        other = Path("results")/intersect126.LABEL
        base = replay(intersect126.ROUTES,other,json.loads((other/"agent.json").read_bytes()))
        assert hashes[0]==hashes[1]
        for a,b in zip(seq,base[0],strict=True):
            assert np.array_equal(a,b)
        for a,b in zip((cap,cost,budget,p,h),(*base[1:4],*base[5:]),strict=True):
            assert np.array_equal(a,b)
        for r in layers:
            assert observed[int(r["turn"]),int(r["layer"])]==int(r["input_fills"])+int(r["verify_fills"])
        if proof is not None:
            for name,sha,table in zip((label,intersect126.LABEL),hashes,(observed,base[4])):
                for turn in range(4):
                    for layer in range(40):
                        proof.append(dict(label=name,ordered_routes_sha256=sha,turn=turn,layer=layer,
                                          measured_fills=table[turn,layer]))
    rows = request_rows(label,root,meta,True,True)
    timings = signatures(root,"per_round_ms ")
    for i,(a,b,r,phase) in enumerate(zip(prev["turns"],data["turns"],rows,timings,strict=True)):
        for k in ("task","input","added","cached","occupied","visible","eos","rounds","accepted","proposed","kv_bytes"):
            assert a[k]==b[k],k
        assert b["passed"] and [b["misses"],b["expert_bytes"]]==counts[i]
        r.update(row_aging=int(enabled),diagnostic=int(index==0),misses=b["misses"],
                 occupied=b["occupied"],passed=int(b["passed"]))
        for k,v in zip(("draft","verify","sample","rollback","publish"),phase.split()[1:],strict=True):
            r[k+"_ms"] = round(float(v)*int(r["rounds"]),6)
    for k in ("min_host_free_GiB","peak_gpu_MiB","peak_rx_MiBs","active_links"):
        rows[0][k] = data[k]
        for r in rows[1:]:
            r[k] = ""
    return rows


def check():
    check_isa()
    proof = read(B/"v128-audit.csv")
    assert len(proof)==320 and len({r["ordered_routes_sha256"] for r in proof})==1
    for i,label in enumerate((LABELS[0],intersect126.LABEL)):
        layers,_ = expected(i==0)
        for row,r in zip(proof[i*160:(i+1)*160],layers,strict=True):
            assert row["label"]==label and row["turn"]==r["turn"] and row["layer"]==r["layer"]
            assert int(row["measured_fills"])==int(r["input_fills"])+int(r["verify_fills"])
    clocks = list(summarize(read(B/"v128-clocks.csv"),RUNS,"row_aging"))
    assert [{k:str(v) for k,v in r.items()} for r in clocks]==read(B/"v128-clock-summary.csv")
    stats = read(B/"v128-hardware.csv")
    assert len(stats)==8
    for r,clock in zip(stats,clocks,strict=True):
        assert r["label"]==clock["label"] and r["phase"]==clock["phase"]
        assert int(r["max_rx_kibs"])>0 and int(r["max_tx_kibs"])>0
    rows = read(B/"v128-trials.csv")
    base = [r for r in read(B/"v121-trials.csv") if r["label"]==intersect126.SOURCE]
    assert len(rows)==20 and len(base)==4
    for index,(label,on) in enumerate(zip(LABELS,ENABLED)):
        part = rows[4*index:4*index+4]
        _,counts = expected(on)
        for t,(a,r) in enumerate(zip(base,part)):
            assert r["label"]==label and r["binary_sha256"]==BINARY
            assert int(r["diagnostic"])==int(index==0) and int(r["row_aging"])==on
            for k in ("seed","visible","eos","rounds","proposals","accepted","rollbacks","kv_bytes",
                      "output_ids_sha256","cached","evaluated"):
                assert r[k]==a[k],(label,k)
            assert int(r["passed"])==1 and int(r["free"])>=640*2**20
            assert [int(r["misses"]),int(r["expert_bytes"])]==counts[t]
            assert 0<float(r["ttft_ms"])<float(r["last_ms"])
        assert int(part[-1]["occupied"])==199194
        first = part[0]
        stream = sum(float(r["last_ms"])-float(r["ttft_ms"]) for r in part)
        follow = sum(float(r["last_ms"]) for r in part[1:])
        print(label,"prefill, cold TTFT, stream, follow, process s, pooled, follow tok/s",
              *(round(n,4) for n in (float(first["prefill_ms"])/1000,float(first["ttft_ms"])/1000,
                  stream/1000,follow/1000,float(first["process_s"]),4511000/stream,2979000/follow)))
    for enabled in (0,1):
        part = [r for r in rows if int(r["row_aging"])==enabled and not int(r["diagnostic"])]
        assert len(part)==8
        stream = sum(float(r["last_ms"])-float(r["ttft_ms"]) for r in part)
        follow = sum(float(r["last_ms"]) for r in part if int(r["seed"])>16)
        print(enabled,"mean prefill, process, pooled, follow",
              *(round(n,4) for n in (mean(float(r["prefill_ms"]) for r in part[::4])/1000,
                  mean(float(r["process_s"]) for r in part[::4]),9022000/stream,5958000/follow)))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"],*([str(i)] for i in range(1,6))):
        raise SystemExit("Use assertions. Optional: step 1 to 5, or export with all five runs.")
    if sys.argv[1:]==["export"]:
        proof = []
        groups = [verify(i,proof) for i in range(5)]
        save(128,"audit",proof)
        save(128,"trials",[r for group in groups for r in group])
        save(128,"hardware",[r for group in groups[1:] for r in hardware(group[0]["label"],group[0])])
        save(128,"clocks",list(samples(128,RUNS)))
        save(128,"clock-summary",list(summarize(read(B/"v128-clocks.csv"),RUNS,"row_aging")))
    elif sys.argv[1:]:
        verify(int(sys.argv[1])-1)
        sys.exit(0)
    check()
