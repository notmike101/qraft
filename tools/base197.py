"""Check that the ordinary spec150 dispatch retains the v192 SM86 code."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

from basalt70 import functions, instructions
from opening58 import B, digest, read


def compare(exe):
    rows = read(B/"v192-instructions.csv")
    prior = {r["symbol"]:(int(r["count"]),r["sha256"]) for r in rows}
    names = sorted(functions(exe))
    assert len(names)==len(prior)==len(rows)==577 and set(names)==set(prior)
    batches = [names[i:i+48] for i in range(0,len(names),48)]
    with ThreadPoolExecutor(max_workers=6) as workers:
        actual = {k:v for group in workers.map(lambda subset:instructions(exe,subset),batches)
                  for k,v in group.items()}
    different = [name for name in names if actual[name]!=prior[name]]
    print(exe.name,digest(exe.read_bytes()),len(names)-len(different),"of",len(names),"kernels unchanged")
    assert not different,different


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=2:
        raise SystemExit("Run python tools/base197.py path/to/spec150.exe with assertions enabled.")
    compare(Path(sys.argv[1]))
