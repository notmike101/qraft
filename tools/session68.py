"""Audit CPU and DMA scheduling separately from unprofiled timings."""
from collections import Counter
from contextlib import closing
import csv
from pathlib import Path
import sqlite3
import subprocess
import sys

from opening58 import B, WIDTHS, digest, process, read, sweeps
from session59 import extract_targets, idle, record, verify_trace
from session61 import exclusive_time
from session63 import audit
from session67 import DRAWS as PRIOR, ROUTES as PRIOR_ROUTES
from trials67 import PAIRS
from trials62 import validate

SOURCE = "agent66-cache-base67"
BASE = Path("profiles/v68-session")
EXE = Path("build/v4-v68-session.exe")
NATIVE = Path("build/host68/spec150.exe")
BINARY = "4f3aadc11284951757aaadc8ea95e09fa66b26c460c638d676db6f8b780551e6"
DRAWS = BASE.with_suffix(".csv")
ROUTES = BASE.with_suffix(".bin")


def save(name, rows):
    with (B/f"v68-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    args.insert(args.index("--group-delta")+1,"--host-overlap")
    return [*args,"--audit-draws",str(DRAWS),"--audit-prefill",str(ROUTES)]


def capture():
    idle()
    validate(SOURCE,True,False,PAIRS)
    record(SOURCE,BINARY,EXE,BASE,__file__,options(),source_exe=NATIVE)


def export():
    rows = validate(SOURCE,True,False,PAIRS)
    live,checks = audit(rows,PRIOR,DRAWS)
    assert DRAWS.read_bytes()==PRIOR.read_bytes()
    assert len(ROUTES.read_bytes())==192574*40*8 and ROUTES.read_bytes()==PRIOR_ROUTES.read_bytes()
    save("audit",checks)
    save("checks",[dict(item=key,sha256=digest(path.read_bytes()),size=path.stat().st_size) for key,path in
                   (("engine",EXE),("routes",ROUTES),("draws",DRAWS))])
    uri = BASE.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        log = verify_trace(db,SOURCE,BINARY,EXE,BASE,__file__,options())
        assert "host_overlap=1" in log and "audit_prefill tokens=192574 bytes=61623680" in log
        stops = [dict(item.split("=") for item in line.split()) for line in log.splitlines() if line.startswith("run=")]
        for fresh,old in zip(stops,rows,strict=True):
            for key in ("seed","visible","eos","rounds","proposals","accepted","rollbacks","fallbacks"):
                assert int(fresh[key])==int(old[key])
            assert int(fresh["free"])>=640*2**20
        spans,shapes = sweeps(db,log)
        save("sweeps",spans)
        save("shapes",shapes)
        nodes = extract_targets(db,live,expected=2429)
        save("targets",nodes)
        save("verification",exclusive_time(db,nodes))


def overlap_rows(version):
    uri = Path(f"profiles/v{version}-session.sqlite").resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        start, = db.execute("SELECT start FROM NVTX_EVENTS WHERE text='draft park'").fetchone()
        api = list(db.execute("""SELECT value, start, end FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                  JOIN StringIds s ON s.id=r.nameId WHERE start<? AND
                  (value LIKE 'cudaHostAlloc%' OR value LIKE 'cudaStreamSynchronize%')
                  ORDER BY start""",(start,)))
        host = [(a,b) for k,a,b in api if k.startswith("cudaHostAlloc")]
        pin_a,pin_b = max(host,key=lambda pair:pair[1]-pair[0])
        copies = list(db.execute("""SELECT start,end,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
                     WHERE copyKind=1 AND start>=? AND end<=? AND bytes>=100000000
                     ORDER BY start""",(pin_b,start)))
        assert len(copies)==82 and copies[-1][2]==417177600
        planes = copies[:-1]
        assert sum(e[2] for e in planes)==15065939968
        wait_a, wait_b = next((a,b) for k,a,b in api if k.startswith("cudaStreamSynchronize")
                              and a>=planes[0][0])
        # On both configurations the final transfer has completed by the
        # time the loader stream returns. CPU packing can overlap transfers.
        assert wait_b>=planes[-1][1]
        load = dict(version=version,pinned_alloc_ns=pin_b-pin_a,upload_start_ns=planes[0][0]-pin_b,
                    upload_end_ns=planes[-1][1]-pin_b,upload_bytes=sum(b for _,_,b in planes),
                    copies=len(planes),upload_ns=sum(b-a for a,b,_ in planes),
                    queued_sync_start_ns=wait_a-pin_b,queued_sync_ns=wait_b-wait_a,
                    packed_and_synced_ns=wait_b-pin_b)
        sweeps=[]
        for i,(begin,end) in enumerate(db.execute("""SELECT start,end FROM NVTX_EVENTS
              WHERE text='prefill layer sweep' ORDER BY start""")):
            gather,done = db.execute("""SELECT start,end FROM NVTX_EVENTS
              WHERE text='parallel ngram gather' AND start>=? AND end<=?""",(begin,end)).fetchone()
            first,second = db.execute("""SELECT start,end,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
                 WHERE copyKind=1 AND start>=? AND end<=? ORDER BY start LIMIT 2""",(begin,end))
            bank,inputs=sorted([first,second],key=lambda x:-x[2])
            assert bank[2]==486539264 and inputs[2]==[269,248,171,63][i]*256*2308
            assert inputs[0]>=done
            kernel = db.execute("""SELECT min(start) FROM CUPTI_ACTIVITY_KIND_KERNEL
                 WHERE start>=? AND end<=?""",(begin,end)).fetchone()[0]
            assert kernel>=max(bank[1],inputs[1])
            sweeps.append(dict(version=version,index=i,gather_ns=done-gather,
                               bank_before_input=int(first==bank),bank_ns=bank[1]-bank[0],
                               input_ns=inputs[1]-inputs[0],input_bytes=inputs[2],
                               overlap_ns=max(0,min(done,bank[1])-max(gather,bank[0])),
                               first_kernel_ns=kernel-begin))
        assert len(sweeps)==4
        return load,sweeps


def trace_export():
    setups,overlaps=[],[]
    for version in (66,67,68):
        setup,stages=overlap_rows(version)
        setups.append(setup)
        overlaps.extend(stages)
    save("setup",setups)
    save("overlap",overlaps)


def trace_check():
    loads=read(B/"v68-setup.csv")
    stages=read(B/"v68-overlap.csv")
    assert len(loads)==3 and len(stages)==12
    for v,item in zip((66,67,68),loads,strict=True):
        row={k:int(n) for k,n in item.items()}
        assert row["version"]==v and row["upload_bytes"]==15065939968 and row["copies"]==81
        assert row["packed_and_synced_ns"]==row["queued_sync_start_ns"]+row["queued_sync_ns"]
        assert row["packed_and_synced_ns"]>=row["upload_end_ns"]>=row["upload_start_ns"]+row["upload_ns"]
        print(v,"pin, first upload, upload, final sync, pack+sync ms",
              *(round(row[key]/1e6,2) for key in ("pinned_alloc_ns","upload_start_ns","upload_ns",
                                               "queued_sync_ns","packed_and_synced_ns")))
        items=[r for r in stages if int(r["version"])==v]
        sweeps=read(B/f"v{v}-sweeps.csv")
        assert len(items)==4
        for i,(r,s) in enumerate(zip(items,sweeps,strict=True)):
            assert int(r["index"])==i and int(r["bank_before_input"])==int(v==68)
            assert int(r["gather_ns"])==int(s["host_gather_ns"])
            assert int(r["input_bytes"])==int(s["chunks"])*256*2308
            assert 0<=int(r["overlap_ns"])<=min(int(r["gather_ns"]),int(r["bank_ns"]))
            assert int(r["first_kernel_ns"])>0
        print(v,"gather, bank, input, overlap, time to first kernels ms",*(round(
            sum(int(r[key]) for r in items)/1e6,2) for key in
            ("gather_ns","bank_ns","input_ns","overlap_ns","first_kernel_ns")))


def check():
    trace_check()
    assert read(B/"v68-audit.csv")==read(B/"v67-audit.csv")
    native,routes,draws = read(B/"v68-checks.csv")
    assert native["sha256"]==BINARY
    assert routes["sha256"]==read(B/"v67-checks.csv")[1]["sha256"] and int(routes["size"])==61623680
    assert draws==read(B/"v67-checks.csv")[2]
    reference = Counter()
    for version in (67,68):
        spans = read(B/f"v{version}-sweeps.csv")
        shapes = read(B/f"v{version}-shapes.csv")
        assert [int(r["chunks"]) for r in spans]==[269,248,171,63]
        counts,parts = Counter(),Counter()
        for phase in spans:
            group = [r for r in shapes if r["start_token"]==phase["start_token"]]
            assert sum(int(r["calls"]) for r in group)==int(phase["calls"])
            assert sum(int(r["elapsed_ns"]) for r in group)==int(phase["summed_ns"])
            assert int(phase["h2d_ns"])==int(phase["h2d_outside_ns"])+int(phase["h2d_overlap_ns"])
            assert int(phase["span_ns"])==sum(int(phase[k]) for k in
                ("busy_ns","h2d_outside_ns","other_copy_only_ns","neither_ns"))
            tiles = [r for r in group if r["kernel"]=="attendTile"]
            r, = tiles
            assert (int(r["grid_x"]),int(r["grid_y"]),int(r["grid_z"]))==(33,2 if version==67 else 4,256)
            assert int(r["block_x"])==256 and int(r["calls"])==10*int(phase["chunks"])
            print(version,phase["start_token"],"tiles, span s",round(int(r["elapsed_ns"])/1e9,5),
                  round(int(phase["span_ns"])/1e9,5))
            for r in group:
                parts[r["kernel"]] += int(r["elapsed_ns"])
                if r["kernel"]!="attendTile":
                    counts[tuple(r[k] for k in ("start_token","kernel","grid_x","grid_y","grid_z","block_x"))] += int(r["calls"])
        if version==67:
            reference = counts
        else:
            assert reference==counts
        print(version,"summed GPU s",[(k,round(v/1e9,4)) for k,v in parts.most_common(9)])
        print("sweeps",{k:round(sum(int(r[k]) for r in spans)/1e9,4) for k in
                       ("span_ns","busy_ns","h2d_ns","h2d_outside_ns","host_gather_ns","h2d_bytes","d2d_bytes")})
    targets = read(B/"v68-targets.csv")
    kernels = read(B/"v68-verification.csv")
    prior = read(B/"v67-verification.csv")
    assert len(targets)==2429
    for a,b in zip(targets,read(B/"v67-targets.csv"),strict=True):
        assert all(a[k]==b[k] for k in ("turn","step","width","nodes"))
    for width in WIDTHS:
        parts = [r for r in kernels if int(r["width"])==width]
        rounds = [r for r in targets if int(r["width"])==width]
        assert sum(int(r["calls"]) for r in parts)==sum(int(r["nodes"]) for r in rounds)
        assert sum(int(r["exclusive_ns"]) for r in parts)==sum(int(r["busy_ns"]) for r in rounds)
        for v,records in ((67,prior),(68,kernels)):
            item, = [r for r in records if int(r["width"])==width and r["kernel"]=="attendTile"]
            assert int(item["calls"])==10*len(rounds)
            print(v,width,"attention summed and exclusive ms",int(item["kernel_ns"])/1e6,int(item["exclusive_ns"])/1e6)
        assert all(r["kernel"]!="deltaGroup" for r in parts)
        assert sum(int(r["calls"]) for r in parts if r["kernel"]=="bankDelta")==30*len(rounds)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["child"]:
        assert digest(EXE.read_bytes())==BINARY
        subprocess.run([EXE,*options()],input=b"next\n"*3,check=True)
    elif sys.argv[1:]==["capture"]:
        capture()
    elif sys.argv[1:]==["export"]:
        export()
        trace_export()
        check()
    else:
        assert len(sys.argv)==1
        check()
