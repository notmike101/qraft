"""Fetch only the Q5_K_S first shard and verify the shared lookup table."""
from pathlib import Path
from shutil import disk_usage
import sys
from fetch224 import digest, fetch
from fetch236 import shards
from layout224 import REVISION

if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=2:
        raise SystemExit("fetch253.py ROOT with assertions enabled")
    root=Path(sys.argv[1])/REVISION
    first,ple=shards("UD-Q5_K_S")
    shared=shards("UD-Q5_K_XL")[1]
    assert first["lfs"]["sha256"]=="e65c5fe755ffb60147fd533a185d310a0a25d09237537dd8081a0d8595401f46"
    assert ple["size"]==shared["size"] and ple["lfs"]["sha256"]==shared["lfs"]["sha256"]
    print("Free before",disk_usage(root).free,flush=True)
    assert digest(root/shared["rfilename"])==ple["lfs"]["sha256"]
    folder=root/"UD-Q5_K_S"
    folder.mkdir(exist_ok=True)
    fetch(first,folder,None)
    print("Free after",disk_usage(root).free,flush=True)
