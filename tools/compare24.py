"""Validate long sessions, saved-prompt experiments and causal draft bypass."""
import csv
import json
import sqlite3
from pathlib import Path
import sys
from compare16 import process, signatures
from compare18 import compare
from draws24 import read, estimate, WIDTHS
from suite22 import CASES, audit


def archive(preview=False):
    CASES["archive"]=("agent24-archive","agent24-archive-count",None)
    label="agent24-preview" if preview else "agent24-archive"
    identity,turns,_=audit("archive",label)
    if preview:
        root=Path("results")
        assert (root/(label+"-inputs")/"preview-v2.txt").is_file()
        # The session logger records group boundaries and output IDs. The audit
        # above checks all initial input bytes against the same frozen files.
        original=root/"agent24-archive"
        groups=signatures(root/label,"history_group=")
        assert len(groups)==5 and groups==signatures(original,"history_group=")
        assert signatures(root/label,"generated_ids ")[0]==signatures(original,"generated_ids ")[0]
        assert (root/label/"answer-0.txt").read_bytes()==(root/"agent24-archive"/"answer-0.txt").read_bytes()
    original,_,_=audit("cache","agent23-inter")
    assert identity==original
    assert turns[0]["input"]==248050
    assert all(t["occupied"]<=248050+8192 for t in turns)
    print("Same executable and settings as 192K v23 review")


def candidate(agent):
    ref,label=("agent23-inter","agent24-skip") if agent else ("v23-inter","v24-skip")
    folder,meta=process(label)
    assert "--skip-uncertain" in meta["args"] and "--audit-draws" not in meta["args"]
    compare([ref,label],agent,("--skip-uncertain",))
    if agent:
        assert audit("cache",label)[2]
        assert meta["sha256"]==process("v24-skip")[1]["sha256"]
    samples,cost=read(agent)
    for i,(s,widths,log,totals) in enumerate(zip(samples,signatures(folder,"widths_123468 "),
                                     signatures(folder,"skip_draft="),signatures(folder,"run="),strict=True)):
        r=estimate(s,cost,.75,.75,4,"after",guard=True,reserve=1536 if agent else 512)
        actual=list(map(int,widths.split()[1:]))
        expected=[r["counts"][w] for w in WIDTHS]
        print(i,log,"width counts",actual,"predicted",expected)
        # A different verification schedule can change the draft features.
        # Score the baseline forecast separately from exact live accounting.
        live={k:int(v) for k,v in (t.split("=") for t in log.split())}
        d=dict(t.split("=") for t in totals.split())
        tail=int(d["rounds"])-live["observed"]-live["skip_draft"]
        assert 0<=tail<=7 and live["skip_draft"]+tail<=actual[0]
        assert live["delivered"]==live["observed"]+int(d["accepted"])
        assert int(d["visible"])==int(d["rounds"])+int(d["accepted"])+1-int(d["eos"])
        print("forecast errors (actual minus estimated) skips",live["skip_draft"]-r["skipped"],
              *[(k,int(d[k])-r[k]) for k in ("rollbacks","rounds","accepted")])


def live_replay():
    rows=[]
    for skip,label,ref in ((False,"v24-replay","v23-inter"),(True,"v24-replay-skip","v24-skip")):
        folder,meta=process(label)
        target=process(ref)[0]
        assert ("--skip-uncertain" in meta["args"])==skip
        assert "--audit-draws" in meta["args"]
        for key in ("generated_ids ","widths_123468 ","skip_draft=","bank_steps=","kv_misses="):
            assert signatures(folder,key)==signatures(target,key),key
        assert (folder/"out.txt").read_bytes()==(target/"out.txt").read_bytes()
        replies=[[] for _ in range(6)]
        with Path(meta["args"][meta["args"].index("--audit-draws")+1]).open() as f:
            for r,i,mass,hit,width,*rest in csv.reader(f):
                assert len(rest)==10
                sample=replies[int(r)]
                assert int(i)==len(sample)
                sample.append(((float(mass),int(hit),int(width),list(map(float,rest[:7]))),
                               tuple(map(int,rest[7:9])),int(rest[9])))
        for s in replies:
            trace={}
            estimate([x[0] for x in s],dict.fromkeys(WIDTHS,10.),.75 if skip else 0.,
                     .75,4,"after",guard=True,trace=trace)
            assert [trace.get(j,(0,0)) for j in range(len(s))]==[x[1] for x in s]
        rows.append(replies)
        print("Verified live anchors, widths and accepted spans",label,sum(len(s) for s in replies))
    for i,(a,b) in enumerate(zip(*rows,strict=True)):
        assert len(a)==len(b)
        assert all(x[2]==y[2] and x[0][:2]==y[0][:2] for x,y in zip(a,b))
        print("reply",i,"match lengths, sampled masses and feature checksums identical. Changed policy widths",
              sum(x[0][2]!=y[0][2] for x,y in zip(a,b)))
        for what,col in (("live decision",1),("feature checksum",2),("confidence or width",0)):
            diff=[j for j,(x,y) in enumerate(zip(a,b)) if x[col]!=y[col]]
            print("reply",i,what,"changed",len(diff),"first",diff[:3])


def profile():
    from trace_groups import summarize
    tag="v24-skip-trace"
    summarize(tag)
    identity=json.loads(Path(f"profiles/{tag}.hash").read_text(encoding="utf-8-sig"))
    assert identity["Hash"].lower()==process("v24-skip")[1]["sha256"].lower()
    db=sqlite3.connect(f"file:profiles/{tag}.sqlite?mode=ro",uri=True)
    try:
        cmd={v for v, in db.execute("SELECT value FROM META_DATA_CAPTURE WHERE name LIKE 'PROCESS_0:ARGUMENT_%'")}
        assert "--profile" in cmd and "--skip-uncertain" in cmd
        regions=dict(db.execute("SELECT text,count(*) FROM NVTX_EVENTS GROUP BY text"))
        print("Ranges",regions)
        assert regions["target verify"]==16 and regions["draft"]==regions["accepted features"]==6
        sql="""SELECT s.value,count(*),sum(k.end-k.start)/1e6 FROM CUPTI_ACTIVITY_KIND_KERNEL k
                 JOIN StringIds s ON s.id=k.shortName GROUP BY s.value ORDER BY sum(k.end-k.start) DESC"""
        for name,n,ms in db.execute(sql).fetchmany(12):
            print(name,n,round(ms,3),"ms")
    finally:
        db.close()


def lower_bound(agent):
    # Hindsight DP. Weight each possible arc by the v23 mean width cost.
    # This optimistic reference has future knowledge. It is never used for serving.
    samples,cost=read(agent)
    reserve=1536 if agent else 512
    for discount in (0,2.0):
        best=base=intervals=0
        for s in samples:
            end=len(s)-int(len(s)==reserve)
            prices=[0.]*(end+1)
            for i in reversed(range(end)):
                prices[i]=min(cost[w]-(discount if w==1 else 0)+prices[min(end,i+min(s[i][1]+1,w))]
                              for w in WIDTHS if w==1 or i+8<=reserve)
            best+=prices[0]
            base+=estimate(s,cost,reserve=reserve)["total"]
            intervals+=len(s)-1
        print("Hindsight only. Scalar discount ms",discount,"mean-price baseline",base,
              "min modeled ms",best,"optimistic tok/s",intervals*1000/best)


if __name__=="__main__":
    if not __debug__: raise RuntimeError("Enable assertions")
    for action in sys.argv[1:]:
        if action=="archive":
            archive()
        elif action=="preview": archive(True)
        elif action=="live": live_replay()
        elif action=="profile": profile()
        elif action=="estimate":
            for agent in (False,True): lower_bound(agent)
        elif action in ("fixed","agent"):
            candidate(action=="agent")
        else:
            raise ValueError(action)
