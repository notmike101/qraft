"""Compare GGUF v3 directories without downloading tensor payloads or parsing model code."""
import collections
import csv
import hashlib
import json
from pathlib import Path
import struct
import sys

REVISION = "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda"
BASE = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/"+REVISION+"/"
QUANTS = ("UD-IQ4_XS","UD-Q4_K_XL","UD-Q5_K_XL","UD-Q6_K_XL","UD-Q8_K_XL")
ROOT = Path("results")
TYPES = ("F32","F16","Q4_0","Q4_1","4","5","Q5_0","Q5_1","Q8_0","Q8_1","Q2_K","Q3_K","Q4_K","Q5_K","Q6_K",
         "Q8_K","IQ2_XXS","IQ2_XS","IQ3_XXS","IQ1_S","IQ4_NL","IQ3_S","IQ2_S","IQ4_XS","I8","I16","I32","I64","F64","IQ1_M","BF16")


def directory(data):
    pos = 0
    def take(n):
        nonlocal pos
        if n<0 or n>len(data)-pos:
            raise ValueError("short GGUF or invalid field")
        pos += n
        return data[pos-n:pos]
    def read(fmt):
        return struct.unpack("<"+fmt,take(struct.calcsize("<"+fmt)))[0]
    def string():
        return take(read("Q"))
    def skip(t):
        if t==8:
            string()
        elif t==9:
            inner,n = read("I"),read("Q")
            if inner==8:
                for _ in range(n):
                    string()
            else:
                if inner==9:
                    raise ValueError("nested array")
                take(n*sizes[inner])
        else:
            take(sizes[t])
    sizes = (1,1,2,2,4,4,4,1,0,0,8,8,8)
    if take(4)!=b"GGUF" or read("I")!=3:
        raise ValueError("GGUF v3 only")
    n,m = read("Q"),read("Q")
    for _ in range(m):
        string()
        skip(read("I"))
    tensors = {}
    for _ in range(n):
        k = string().decode()
        dims = tuple(read("Q") for _ in range(read("I")))
        kind = read("I")
        assert k not in tensors
        tensors[k] = (dims,TYPES[kind] if kind<len(TYPES) else str(kind),read("Q"))
    return (pos+31)//32*32,tensors


def index():
    path = ROOT/f"hf35-index-{REVISION}.json"
    if not path.exists():
        import requests
        r = requests.get(f"https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF/revision/{REVISION}?blobs=true",timeout=30)
        r.raise_for_status()
        path.write_bytes(r.content)
    info = json.loads(path.read_text(encoding="utf-8-sig"))
    assert info["sha"]==REVISION
    return info["siblings"]


def header(file):
    import requests
    length = 16*1024**2
    p = ROOT/("layout224-"+Path(file["rfilename"]).name+".head")
    if not p.exists():
        with requests.get(BASE+file["rfilename"],headers={"Range":f"bytes=0-{length-1}"},
                          stream=True,timeout=60) as r:
            r.raise_for_status()
            assert r.status_code==206 and r.headers["Content-Range"]==f"bytes 0-{length-1}/{file['size']}"
            data = r.raw.read(length)
            assert len(data)==length
            directory(data)
            p.write_bytes(data)
    return p.read_bytes()


def inspect():
    ROOT.mkdir(parents=True,exist_ok=True)
    files = index()
    orig = Path("C:/models/Qwen4-35B-A3B/UD-Q4_K_XL")
    with open("benchmarks/v58-artifacts.csv") as f:
        refs = [orig/r["file"] for r in csv.DictReader(f)][:2]
    for q in QUANTS:
        pair = sorted((f for f in files if f["rfilename"].startswith(q+"/")),key=lambda f:f["rfilename"])
        assert len(pair)==2,q
        for i,file in enumerate(pair):
            with refs[i].open("rb") as old:
                _,before = directory(old.read(16*1024**2))
            data = header(file)
            start,now = directory(data)
            assert before.keys()==now.keys()
            for key in before:
                if now[key][0]!=before[key][0]:
                    assert (q,key,before[key][0],now[key][0])==(
                        "UD-Q8_K_XL","blk.40.ffn_gate_inp_shexp.weight",(2048,),(2048,1))
            diff = collections.Counter((before[k][1],now[k][1],k.split(".")[-2]) for k in before if before[k][1]!=now[k][1])
            changed = sum(diff.values())
            print(q,i+1,start,len(now),changed,sorted(diff.items())[:15],flush=True)
            yield dict(quant=q,shard=i+1,bytes=file["size"],sha256=file["lfs"]["sha256"],
                       directory_bytes=start,header_sha256=hashlib.sha256(data[:start]).hexdigest(),
                       tensors=len(now),changed_types=changed,
                       transitions=" ".join(f"{k}:{a}>{b}={n}" for (a,b,k),n in sorted(diff.items())))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    path = Path("benchmarks/v224-layout.csv")
    if sys.argv[1:]==["export"]:
        rows = list(inspect())
        with path.open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==10
    for q in QUANTS:
        pair = [r for r in rows if r["quant"]==q]
        assert [int(r["tensors"]) for r in pair]==[911,1]
        print(q,round(sum(int(r["bytes"]) for r in pair)/2**30,3),"GiB",sum(int(r["changed_types"]) for r in pair),"changed tensor types")
