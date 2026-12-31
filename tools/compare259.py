"""Measure exact long-prompt paging. Miss counts may change, target decisions may not."""
import csv
import re
import sys
from hashlib import sha256

from parity235 import verify
from runs233 import ROOT, counters, summarize
from storage226 import save

ORDER=["base259-cache-a","long259-cache-a","long259-cache-b","base259-cache-b","long259-fixed-a"]
LIMITS={"long259":192000,"base259":150000,"mid259":176000,"short259":160000}


def records(label):
    return (ROOT/label/"log.txt").read_text().splitlines()


def fields(lines,key):
    return [dict(re.findall(r"(\w+)=([\d.]+)",s)) for s in lines if s.startswith(key)]


def check(label):
    variant,case,_=label.split("-")
    ref=f"fade250-{case}-a"
    limit=LIMITS[variant] if case=="cache" else 150000
    lines=records(label)
    assert all(s in lines for s in ("age_on_append=1","panel_gdn_q6=1","prompt_gdn_q6=1",
                                   "cold_gate=2",f"paged_prompt_tokens={limit}"))
    assert [s for s in lines if s.startswith("widths_123468 ")]==[
        s for s in records(ref) if s.startswith("widths_123468 ")]
    kv=fields(lines,"kv_misses=")
    assert len(kv)==(4 if case=="cache" else 6) and all(
        int(r["kv_misses"])*8192==int(r["kv_link_bytes"]) for r in kv)
    compact,=fields(lines,"prompt_kv ")
    assert int(compact["pinned"])==limit*8*2048
    assert int(compact["reclaimed"])==limit*8*2048-96000*8192
    bank,=fields(lines,"expert_cache ")
    if limit==150000:
        parity=verify(label,ref)
    else:
        with open("benchmarks/v258-forecast.csv") as f:
            data=[r for r in csv.DictReader(f) if int(r["paged_tokens"])==limit]
        assert len(data)==8 and bank["capacity"]==data[0]["slots"]
        demand=[]
        for t in range(4):
            hits=sum(int(r["expert_misses"]) for r in data if int(r["turn"])==t)
            demand.append(f"misses={hits} link_bytes={hits*2301952}")
        parity=verify(label,ref,expected_fills=demand,changed_pages=True)
    parity.update(window=limit,slots=bank["capacity"],pinned=compact["pinned"],
                  reclaimed=compact["reclaimed"],compact_ms=compact["ms"],
                  page_counts=sha256(str(kv).encode()).hexdigest())
    return parity


def link(label):
    # Whole-process NVML snapshots. Sparse device-wide samples do not
    # distinguish an expert read from PCIe transfers by other clients.
    with (ROOT/label/"host.csv").open() as f:
        samples=list(csv.DictReader(f))
    times=[float(r["seconds"]) for r in samples]
    assert len(times)>1 and all(a<b for a,b in zip(times,times[1:]))
    summary=dict(name=label,samples=len(times),span_s=times[-1]-times[0])
    for direction in ("rx","tx"):
        rates=[1024*int(r[f"gpu_{direction}_KiBs"]) for r in samples]
        summary[direction+"_Bps_max"]=max(rates)
        summary[direction+"_sampled_GB"]=sum(
            (r+l)*.5*(b-a) for a,b,l,r in zip(times,times[1:],rates,rates[1:]))/1e9
    return summary


def export(labels):
    parity=[check(k) for k in labels]
    assert len({r["sha256"] for r in parity})==1
    fixed,turns=[],[]
    starts=[summarize(k,fixed,turns) for k in labels]
    resources=[counters(k) for k in labels]
    for case in ("cache","fixed"):
        paired=[r for r in starts if "-"+case+"-" in r["name"]]
        if paired:
            assert len({s["prompt"] for s in paired})==1
            if case=="cache":
                assert all(s["checks"]==4 for s in paired)
    for pair in {k.rsplit("-",1)[0] for k in labels}:
        rows=[r for r in parity if r["label"].startswith(pair+"-")]
        assert len({r["page_counts"] for r in rows})==1
    for kind,rows in (("parity",parity),("starts",starts),("resources",resources),("link",[link(k) for k in labels]),
                      ("review",turns),("fixed",fixed)):
        if rows:
            save(f"benchmarks/v259-{kind}.csv",rows)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    if sys.argv[1:]:
        label=sys.argv[1]
        print("matched",check(label)["visible"])
        r=summarize(label,[],[])
        c=counters(label)
        print(r["prefill_s"],r["pooled_tps"],r["followup_tps"],r["wall_s"],c["misses"],
              c["kv_bytes"],c["min_sample_free_MiB"])
    else:
        export(ORDER)
