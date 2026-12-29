"""Match the signed prompt kernels in the verifier, packed test and v141 replay."""
from pathlib import Path
import sys

from basalt70 import instructions
from isa103 import compare
from opening58 import B, digest, read
from tiles94 import save as write

NATIVE = Path("build/signed142/spec150.exe")
BINARY = "b9b0182acccf112e518dafc90de744ad75c57539e9d827410834a8ae04efee8c"
PROBE = Path("build/signed142/mixed_bytes.exe")
PROBE_HASH = "254dcac5730dd336ab62d15ac00c6c968bfab5771a00df668062efc0e98ac31c"


def save(name,rows):
    write(142,name,rows)


def selected():
    return {r["symbol"]:r for r in read(B/"v141-replay-isa.csv")
            if "byte_q87product" in r["symbol"] and "ELi5E" in r["symbol"]}


def export_packed():
    assert digest(PROBE.read_bytes())==PROBE_HASH
    assert "ERROR SUMMARY: 0 errors" in Path("results/v142-memcheck.log").read_text()
    assert read(Path("results/v142-packed.csv"))==[
        dict(zip(("token","layer","inputs","outputs","batch","packed","exact"),line.split(","),strict=True))
        for line in Path("results/v142-memcheck.log").read_text().splitlines() if line[:1].isdigit()]
    save("packed",read(Path("results/v142-packed.csv")))
    save("probe",[dict(symbol=k,count=n,sha256=h) for k,(n,h) in instructions(PROBE,list(selected())).items()])



def check():
    old = {r["symbol"]:r for r in read(B/"v137-instructions.csv")}
    new = {r["symbol"]:r for r in read(B/"v142-instructions.csv")}
    probe = {r["symbol"]:r for r in read(B/"v142-probe.csv")}
    assert len(old)==522 and len(new)==524 and len(probe)==2
    for key,row in old.items():
        assert row==new[key],key
    assert set(new)-set(old)==set(probe)==set(selected())
    for key,row in selected().items():
        assert probe[key]==new[key]=={k:row[k] for k in probe[key]},key
    cases = [(r,b) for r in read(B/"v90-compute.csv") for b in (240,256)]
    assert len(cases)==18
    for (r,b),row in zip(cases,read(B/"v142-packed.csv"),strict=True):
        assert all(row[k]==r[k] for k in ("token","layer","inputs","outputs"))
        assert int(row["batch"])==b and int(row["packed"])==b*int(r["inputs"])
        assert int(row["exact"])==b*int(r["outputs"])
    print("522 unchanged kernels, both signed projections match v141 and all 18 packed cases passed.")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Use assertions. Export needs both original binaries.")
    if sys.argv[1:]:
        export_packed()
        save("instructions",list(compare(NATIVE,BINARY)))
    check()
