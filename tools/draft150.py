"""Evidence for the isolated BF16 DFlash2 experiment. No serving rate is inferred."""
import csv
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
from statistics import median

root=Path("results")
def trajectories(run):
    return [r for r in (root/run/"log.txt").read_text().splitlines()
            if r.startswith(("prompt_ids ", "generated_ids "))]
def check():
    assert trajectories('v2-control')==trajectories('v2-taps')==trajectories('v4-mixed-taps')
    for label in ["exact","exact-mixed","split-exact"]:
        path=root/f'v6-{label}.txt'
        rows=[list(map(int,re.findall(r'=(\d+)',s))) for s in path.read_text().splitlines() if s.startswith("seed=")]
        assert len(rows)==6 and [r[0] for r in rows]==list(range(16,22))
        assert [sum(col) for col in zip(*rows)][1:]==[2125,14875,238000]
def parse(path):
    rows=[]
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.startswith("seed="):
            continue
        header,depth=line.split(" matches_by_depth ")
        fields=dict(s.split("=") for s in header.split())
        seed,rounds,visible=[int(fields[k]) for k in ("seed","rounds","visible_after_anchor")]
        ms=float(fields["offline_ms_per_round"])
        counts=list(map(int,depth.split()))
        assert len(counts)==7 and counts==sorted(counts,reverse=True) and counts[0]<=rounds
        assert visible<=rounds+sum(counts)<=visible+1
        rows.append((seed,rounds,visible,ms,counts))
    assert [r[0] for r in rows]==list(range(16,22))
    assert sum(r[2] for r in rows)==2125
    return rows
def stats(label,rows):
    rounds=sum(r[1] for r in rows)
    draft=sum(r[1]*r[3] for r in rows)/rounds
    committed=2125/rounds
    return [label,rounds,round(committed,4),round(draft,4),round(1000*committed/305.351-draft,4),
            *map(sum,zip(*(r[4] for r in rows)))]
def report(labels):
    check()
    baseline=parse(root/"v2-proposal.txt")
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['mode','rounds','visible_per_round','draft_ms','remaining_ms_at_goal',*[f'match{i}' for i in range(1,8)]])
    for label in labels:
        rows=parse(root/f'v6-{label}.txt')
        if label in ('control','control2','gpu','gpu2','graph','graph2'):
            assert [r[:3]+r[4:] for r in rows]==[r[:3]+r[4:] for r in baseline]
        out.writerow(stats(label,rows))

def profile(label):
    base=Path("profiles",f"v6-{label}")
    exe=Path("build/v6-proposal.exe")
    assert hashlib.sha256(exe.read_bytes()).hexdigest()==json.loads(base.with_suffix('.hash').read_text(encoding='utf-8-sig'))['Hash'].lower()
    db=sqlite3.connect(base.with_suffix('.sqlite').resolve().as_uri()+"?mode=ro",uri=True)
    cmd=db.execute("select value from META_DATA_CAPTURE where name='PROCESS_0:COMMAND'").fetchone()[0]
    assert cmd.replace(chr(92),'/').endswith(exe.as_posix())
    events=db.execute('select s.value,k.start,k.end,k.globalPid from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName order by k.start').fetchall()
    assert sum(r[0]=='embed' for r in events)==8 and sum(r[0]=='shortlist' for r in events)==8
    assert len({r[3] for r in events})==1
    copies=db.execute('select copyKind,count(*),sum(bytes),sum(end-start)/1e6 from CUPTI_ACTIVITY_KIND_MEMCPY group by 1').fetchall()
    total=(events[-1][2]-events[0][1])/1e6
    busy=sum(r[2]-r[1] for r in events)/1e6
    print(label,cmd,len(events),"kernels first to last ms",round(total,4),"kernel ms",round(busy,4),"outside kernels ms",round(total-busy,4))
    print('copy kind, calls, bytes, duration ms',copies)
    by={}
    for name,s,e,_ in events:
        by[name]=by.get(name,0)+(e-s)/8e6
    for key,t in sorted(by.items(),key=lambda z:-z[1])[:12]:
        print(key[:78],round(t,5),'ms/round')
    db.close()

if __name__=='__main__':
    if sys.argv[1]=='--profile':
        for tag in sys.argv[2:]:
            profile(tag)
    else:
        report(sys.argv[1:])