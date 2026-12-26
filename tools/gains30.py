"""Rebuild the v4 to v30 account from full 150K sessions, including intermediate builds."""
import csv
import json
from pathlib import Path
from statistics import mean, median
from compare150 import read
from compare16 import process, signatures
from spec_report import pooled,trace,BASE,GOAL
from progress150 import COLLECTION

P=Path("results")
changes={
4:("TUNING","Scalar target generation, packed matrices, resident expert cache and paged prefix."),
5:("DOUBLE","Split attention work and adjust KV layout. Test rollback and grouped expert products."),
6:("DRAFT","Add the BF16 DFlash2 proposer, five target feature taps, variable verification widths, ranked expert placement and CUDA graph replay."),
7:("FUSED","Fuse residual mixing, overlap attention work and replay accepted draft state through CUDA graphs."),
8:("PROMPT","Include high-ID prompt tokens in the draft vocabulary and batch expert products across proposals."),
9:("ROUTING","Fuse routing decisions, use specialized projection shapes and remove redundant GPU launches."),
10:("ATTENTION","Group sparse attention and borrow temporary memory for wider layer sweeps during prefill."),
11:("MATRIX","Pack Q4 and Q5 on eight CPU workers using SSE2. Vectorize residual projections."),
12:("DENSE","Batch dense BF16 and FP32 prompt products. Faster prefill with slightly slower measured generation."),
13:("EXPERT","Protect frequently used experts, use prompt statistics in placement and mask duplicate routing work."),
14:("BATCH","Combine gate and up projections per warp. Batch target candidate selection and return a shortlist with a fallback."),
16:("GROUP","Group draft attention queries that reuse the same keys and values. Batch known follow-up inputs in agent mode."),
17:("TRANSFER","Pack Q6 on the CPU and overlap loading expert down weights with gate and up computation."),
18:("WIDTH","Select among 1, 2, 3, 4, 6 and 8 verified positions using confidence and measured cost."),
19:("GATE","Extract packed Q4 and Q5 group scales directly and tune the register budget."),
20:("JOINT","Combine related attention and DeltaNet projections into shared launch grids."),
21:("SCALAR","Pair single-position gate and up products. Specialize prompt projections."),
22:("PAGES","Filter and select sparse attention pages in parallel, preserving selection order."),
23:("SHARED","Interleave shared and routed expert work. Specialize Q4 and Q5 prompt products."),
25:("ROWS","Reuse activations over four down-projection output rows per warp."),
26:("HEAD","Side experiment only. Share the target output matrix with the draft to free more expert slots. Reverted."),
27:("LANES","Vectorize Q8 residual loads, keeping the separate draft head from v25."),
28:("BIAS","Use byte permutation and fused arithmetic for exact minimum decoding in Q4 and Q5 expert projections."),
29:("TILES","Use custom BF16 Tensor Core kernels for the narrow draft matrices, including its output projection."),
30:("SIX","Repack signed six-bit fields for down projections and the full target head. Tune Q5 down projections."),
}
def measure(labels,ref):
    rows=[]
    totals={}
    trials=set()
    hashes=set()
    for label in labels:
        folder,meta=process(label)
        assert read(folder,"generated_ids")==read(ref,"generated_ids")
        assert read(folder,"prompt_ids")==read(ref,"prompt_ids")
        assert (folder/"out.txt").read_bytes()==(ref/"out.txt").read_bytes()
        trials.add(meta["pid"])
        hashes.add(meta["sha256"])
        with (folder/"timings.csv").open() as f:
            actual=list(csv.DictReader(f))
        assert len(actual)==6 and all(int(r["seed"])==16+i and int(r["eos"])==1 for i,r in enumerate(actual))
        if "--fresh" in meta["args"]:
            assert len(signatures(folder,"cached=0 evaluated=150000"))==1
            assert len(signatures(folder,"cached=150000 evaluated=0"))==5
        else:
            assert int(actual[0]["evaluated"])==150000 and all(int(r["cached"])==150000 for r in actual[1:])
        for r in actual:
            for key in ("rounds","proposals","accepted","link_bytes","kv_link_bytes"):
                totals[key]=totals.get(key,0)+int(r.get(key,0))
            for key in ("draft_ms","verify_ms"):
                totals[key]=totals.get(key,0)+float(r.get(key,0))*int(r.get("rounds",0))
        rows.extend(trace(label))
    assert len(trials)==2 and len(hashes)==1 and sum(r["visible"] for r in rows)==4262
    cold=[r for r in rows if r["first"]]
    return dict(speed=pooled(rows),warm=pooled([r for r in rows if not r["first"]]),cold=pooled(cold),
                seconds=4250/pooled(rows),lowest=min(r["rate"] for r in rows),above=sum(r["rate"]>=300 for r in rows),
                prefill=mean(r["pre"] for r in cold)/1000,ttft=mean(r["ttft"] for r in cold)/1000,
                gap=median(r["p95"] for r in rows),**totals)

def main():
    if not __debug__: raise RuntimeError("enable assertions")
    labels={int(tag.split("-")[0][1:]):[f"v4-{tag}-{side}" for side in "ab"]
            for tag,_,_ in COLLECTION if int(tag.split("-")[0][1:])<=30}
    labels.update({4:["v4-slim-fresh","v4-slim-repeat"],5:["v4-double-split","v4-double-repeat"]})
    for n,name in [(6,"padded"),(7,"fused"),(8,"prompt")]:
        labels[n]=[f"v4-v{n}-{name}-{side}" for side in "ab"]
    data={}
    for n,(doc,_) in changes.items():
        assert Path(doc+"150.md").is_file()
        row=data[n]=measure(labels[n],P/labels[4][0])
        print(n,round(row["speed"],4),round(row["prefill"],4))
    assert abs(data[4]["speed"]-BASE)<1e-6
    (P/"v30-breakdown.json").write_text(json.dumps(data,indent=2)+"\n")
    lines=["| Stage | Pooled tok/s | Change in tok/s | Mean prefill | Engineering changes |",
           "|---|---:|---:|---:|---|"]
    previous=4
    for n,(doc,note) in changes.items():
        row=data[n]
        delta=f"{row['speed']-data[previous]['speed']:+.2f}" if n!=4 else "—"
        if n!=26: previous=n
        lines.append(f"| [v{n}]({doc}150.md) | {row['speed']:.2f} | {delta} | {row['prefill']:.2f} s | {note} |")
    out=Path("GAINS150.md")
    header,tail=out.read_text(encoding="utf-8").split("<!-- begin results -->")
    tail=tail.split("<!-- end results -->")[1]
    out.write_text(header+"<!-- begin results -->\n"+"\n".join(lines)+"\n<!-- end results -->"+tail,encoding="utf-8")
if __name__=="__main__": main()
