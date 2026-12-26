"""Audit fixed 150K replays and compare prefill and generation costs separately."""
import csv
from pathlib import Path
import re
import statistics as st
import sys
from compare16 import process, signatures

def layouts():
    for path in sorted(Path("results").glob("v17-lane-*.log")):
        s = path.read_text()
        for width in (2,4,8):
            rows = re.findall(fr"width={width} arm=(\d) ms=([.0-9]+)",s)
            assert [a for a,_ in rows] == list("01100110")
            for arm in (0,1):
                assert f"exact b={width} logits=3973120 arm={arm}" in s
            a,b = [st.median(float(t) for arm,t in rows if arm==flag) for flag in "01"]
            print(path.stem,width,round(a,5),round(b,5),round(100*(b/a-1),2))

def compare(groups,fresh):
    ref = None
    for key,labels in groups.items():
        rows = []
        init,model,pre = [],[],[]
        for label in labels:
            folder,meta = process(label)
            args = meta["args"]
            assert ("--fresh" in args)==fresh and "--group-draft" in args
            assert ("--host-six" in args)==(key in ("pack","split"))
            assert ("--split-fill" in args)==(key=="split")
            assert args[args.index("--vocab")+1]=="65536"
            with (folder/"timings.csv").open() as f:
                part = list(csv.DictReader(f))
            assert len(part)==6 and sum(int(r["visible"]) for r in part)==2131
            assert all(int(r["seed"])==16+i and int(r["eos"])==1 for i,r in enumerate(part))
            checks = signatures(folder,("generated_ids ","widths ","prompt_ids ","diagnostic_fixture=",
                                "cached=","kv_misses=","bank_steps=","expert_cache ","relocate ","sweep_space="))
            assert len(signatures(folder,"generated_ids "))==6
            sig = checks,(folder/"out.txt").read_bytes(),[[r[k] for k in
                  ("seed","visible","rounds","accepted","proposals","rollbacks","fallbacks")] for r in part]
            if ref is None:
                ref = sig
            assert sig==ref,label
            def last(prefix):
                line, = signatures(folder,prefix)
                return float(line.split("=")[-1])
            init.append(last("bank_init slots="))
            model.append(last("host_workers="))
            if fresh:
                assert len(signatures(folder,"cached=0 evaluated=150000"))==1
                pre.append(last("prefill_ms=")/1000)
            print(label, "matched visible IDs, bytes, route requests, placement and acceptance",
                  "pooled",round(2125000/sum(float(r["visible_ms"]) for r in part),4),
                  "first TTFT ms",part[0]["ttft_ms"])
            rows += part
        def total(k):
            return sum(float(r[k]) for r in rows)
        def mean_ms(k):
            return round(sum(float(r[k])*int(r["rounds"]) for r in rows)/total("rounds"),5)
        pooled = 1000*(total("visible")-len(rows))/total("visible_ms")
        print(key,"pooled",round(pooled,6),"avg model ms",round(st.mean(model),2),
              "avg bank ms",round(st.mean(init),2),"prefill s",pre,"verify ms",mean_ms("verify_ms"),
              "draft ms",mean_ms("draft_ms"),"min free MiB",min(int(r["free"]) for r in rows)/2**20)

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    layouts()
    if len(sys.argv)==1:
        compare({arm:[f"v17-{arm}{i}" for i in ("","2")] for arm in ("base","pack","split")},False)
    else:
        assert sys.argv[1] in ("pack","split")
        compare({key:[f"v4-{label}-{i}" for i in "ab"] for key,label in
                 [("control","v16-group"),(sys.argv[1],"v17-live-"+sys.argv[1])]},True)
