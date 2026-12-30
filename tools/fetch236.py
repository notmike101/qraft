"""Fetch the distinct Q5_K_M shard and verify the identical existing PLE file."""
import sys
from pathlib import Path
from fetch224 import fetch, digest
from layout224 import REVISION,index


def shards(q):
    items=sorted((f for f in index() if f["rfilename"].startswith(q+"/")),key=lambda f:f["rfilename"])
    assert len(items)==2
    return items


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=2:
        raise SystemExit("python tools/fetch236.py ROOT with assertions enabled")
    root=Path(sys.argv[1])/REVISION
    first,ple=shards("UD-Q5_K_M")
    base=shards("UD-Q5_K_XL")[1]
    assert ple["size"]==base["size"] and ple["lfs"]["sha256"]==base["lfs"]["sha256"]
    path=root/base["rfilename"]
    assert path.stat().st_size==ple["size"] and digest(path)==ple["lfs"]["sha256"]
    print("Shared read-only PLE verified",ple["lfs"]["sha256"],flush=True)
    folder=root/"UD-Q5_K_M"
    folder.mkdir(exist_ok=True)
    fetch(first,folder,None)
