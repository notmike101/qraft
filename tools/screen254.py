"""Screen one fresh start per workload without pooling unlike models."""
import csv
import json
import sys
from qualification234 import heldout, identify, opening
from runs233 import ROOT, report, counters, save

binary="912e1366328e45c1b038103a4560c509406482b24752da2dda7b607bcf9468fb"


def compare_reference():
    from reference253 import read
    rows=[]
    for task,case in (("review","cache"),("mail","mail")):
        ref=read(task)
        native=ROOT/f"q254-{case}-a"
        text=(native/"log.txt").read_text().splitlines()
        assert f"cached=0 evaluated={ref['prompt_tokens']}" in text
        tokens=list(map(int,next(s for s in text if s.startswith("generated_ids ")).split()[1:]))
        eos="eos=1" in next(s for s in text if s.startswith("run=0 "))
        with (ROOT/("ref253b-"+task)/"draws.csv").open() as f:
            ref_ids=[int(t["reference"]) for t in csv.DictReader(f)]
        if ref["eos"]:
            assert ref_ids.pop() in (248046,248044)
        common=next((i for i,(a,b) in enumerate(zip(ref_ids,tokens)) if a!=b),min(len(tokens),len(ref_ids)))
        if task=="mail":
            assert tokens==ref_ids and eos and ref["eos"]
            assert (native/"answer-0.txt").read_text(encoding="utf8").strip()==(
                ROOT/"ref253b-mail"/"answer.txt").read_text(encoding="utf8").strip()
        rows.append(dict(**ref,native_visible=len(tokens),native_eos=eos,common_visible=common,
                         native_first_mismatch=tokens[common] if common<len(tokens) else "",
                         reference_first_mismatch=ref_ids[common] if common<len(ref_ids) else ""))
    save("benchmarks/v254-independent.csv",rows)


def export():
    totals=[]
    held=[]
    for case in ("cache","fixed","mail","batch"):
        name=f"q254-{case}-a"
        control="q223-cache-223-a" if case=="cache" else f"q223-{case}-223-a-full"
        folder=ROOT/name
        log=(folder/"log.txt").read_text()
        assert "min_free_vram_mib=640 min_free_ram_mib=16384" in log
        assert "dynamic35=1 embed_bytes=2176 output_bytes=2176 input_bytes=1552" in log
        assert "panel_head_q8=1" in log
        args=identify(name,binary)
        if case=="fixed":
            assert args==json.loads(open("benchmarks/v223-args.json").read())
        else:
            assert opening(name)==opening(control)
            assert args==identify(control)
        sample=counters(name)
        assert int(sample["host_layers"])==(12 if case=="fixed" else 15)
        if case in ("mail","batch"):
            rows=list(heldout(case,254,binary))
            held.extend(rows)
            totals.append(sample)
            print(case,rows[-1]["prefill_s"],rows[-1]["wall_s"],[r["passed"] for r in rows[-4:]])
    report("benchmarks/v254",["q254-cache-a","q254-fixed-a"])
    save("benchmarks/v254-heldout.csv",held)
    save("benchmarks/v254-heldout-resources.csv",totals)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    if sys.argv[1:]==["reference"]:
        compare_reference()
    else:
        export()
