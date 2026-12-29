"""Match every existing SM 86 kernel plus the new post-attention mixer."""
from pathlib import Path
import sys

from basalt70 import instructions
from isa103 import compare
from opening58 import B, digest, read
from tiles94 import save as write

NATIVE = Path("build/inject117/spec150.exe")
BINARY = "ab212fcf8d7089c8d9081ebe010f441b3ea502796b7f0b843dbffd84eb0e1d79"
PROBE = Path("build/inject117/inject_mixer.exe")
PROBE_HASH = "bc65914c24792470a8a9590d11f518f7a39943eb4de238575c74310909b4f03b"


def save(name,rows):
    write(117,name,rows)


def check():
    prior = {r["symbol"]:r for r in read(B/"v114-instructions.csv")}
    replay = read(B/"v116-instructions.csv")
    assert len(prior)==507 and len(replay)==7 and replay==read(B/"v117-probe.csv")
    new, = (r for r in replay if "injectPackedILi1E" in r["symbol"])
    assert new["symbol"] not in prior
    prior[new["symbol"]] = new
    for r in read(B/"v117-instructions.csv"):
        assert r==prior.pop(r["symbol"]),r["symbol"]
    assert not prior
    print("Matched 507 prior kernels, the new injection kernel and all seven probe kernels")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        assert digest(PROBE.read_bytes())==PROBE_HASH
        names = [r["symbol"] for r in read(B/"v116-instructions.csv")]
        save("probe",[dict(symbol=k,count=n,sha256=sha)
                      for k,(n,sha) in sorted(instructions(PROBE,names).items())])
        save("instructions",list(compare(NATIVE,BINARY)))
    else:
        assert len(sys.argv)==1
    check()
