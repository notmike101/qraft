"""Fetch only pinned GGUF shards to a new directory. Verify content, preserve existing files."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil
import sys
import time

import requests
from layout224 import index, BASE, REVISION, ROOT, QUANTS

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def fetch(item,folder,previous):
    name = Path(item["rfilename"]).name
    n = item["size"]
    sha = item["lfs"]["sha256"]
    dest = folder/name
    if dest.exists():
        if dest.stat().st_size!=n or digest(dest)!=sha:
            raise FileExistsError(dest)
        print("Already verified",name,flush=True)
        return
    partial = dest.with_suffix(".part")
    manifest = dest.with_suffix(".parts")
    if not partial.exists():
        if manifest.exists():
            raise FileExistsError(manifest)
        if shutil.disk_usage(folder).free < n + 40*2**30:
            raise OSError("Not enough headroom for this file")
        with partial.open("xb") as f:
            f.truncate(n)
        manifest.write_text(sha+"\n")
    lines = manifest.read_text().splitlines()
    if partial.stat().st_size!=n or lines[0]!=sha:
        raise ValueError("Different incomplete download")
    present = set(map(int,lines[1:]))
    if previous and previous.is_file() and previous.stat().st_size==n and digest(previous)==sha:
        print("Verified existing payload, making an independent copy",name,flush=True)
        with previous.open("rb") as src,partial.open("r+b") as dst:
            shutil.copyfileobj(src,dst,8*2**20)
    else:
        width = 32*2**20
        def get(i):
            if i in present:
                return i
            off = i*width
            end = min(off+width,n)-1
            for attempt in range(5):
                try:
                    with requests.get(BASE+item["rfilename"],headers={"Range":f"bytes={off}-{end}"},
                                      stream=True,timeout=(12,60)) as response:
                        if response.status_code!=206 or response.headers.get("Content-Range")!=f"bytes {off}-{end}/{n}":
                            raise ValueError(f"invalid range response {response.status_code}")
                        with partial.open("r+b") as out:
                            out.seek(off)
                            for buf in response.iter_content(2**20):
                                if out.tell()+len(buf)>end+1:
                                    raise ValueError("excess data")
                                out.write(buf)
                            if out.tell()!=end+1:
                                raise ValueError("short read")
                    return i
                except (requests.RequestException,ValueError) as exc:
                    print(i,type(exc).__name__,attempt,flush=True)
                    if attempt==4:
                        raise RuntimeError(f"cannot fetch chunk {i}") from None
                    time.sleep(2**attempt)
        count = (n+width-1)//width
        with manifest.open("a",buffering=1) as log,ThreadPoolExecutor(max_workers=4) as pool:
            for i in pool.map(get,range(count)):
                if i not in present:
                    print(i,file=log)
                if i%16==0 or i+1==count:
                    print(name,i+1,count,time.ctime(),flush=True)
    if digest(partial)!=sha:
        raise ValueError("payload hash mismatch")
    partial.rename(dest)
    print("Verified",name,n,sha,flush=True)


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=3 or sys.argv[1] not in QUANTS:
        raise SystemExit("python tools/fetch224.py QUANT NEW_ROOT")
    q = sys.argv[1]
    folder = Path(sys.argv[2])/REVISION/q
    folder.mkdir(parents=True,exist_ok=True)
    ROOT.mkdir(parents=True,exist_ok=True)
    files = sorted([f for f in index() if f["rfilename"].startswith(q+"/")],key=lambda r:r["rfilename"])
    assert len(files)==2
    for i,item in enumerate(files):
        prev = None
        if i==1 and q=="UD-Q4_K_XL":
            prev = Path("C:/models/Qwen4-35B-A3B/UD-Q4_K_XL")/Path(item["rfilename"]).name
        fetch(item,folder,prev)
