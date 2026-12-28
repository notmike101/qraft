"""Check the v76 controls and the four v77 additions in the actual v78 executable."""
from pathlib import Path
import sys

from basalt70 import functions, instructions
import fold77
from opening58 import B, digest, read
from session78 import BINARY, NATIVE, save


def references():
    return {r["symbol"]:(int(r["candidate_count"]),r["candidate"]) for r in read(B/"v76-instructions.csv")}


def compare():
    probe = Path("build/fold77/prompt_fold.exe")
    assert digest(probe.read_bytes())==fold77.BINARY and digest(NATIVE.read_bytes())==BINARY
    prior = references()
    names = sorted(functions(NATIVE))
    added = sorted(set(names)-prior.keys())
    assert len(added)==4 and len(set(names))==len(names)==len(prior)+4
    assert all("prompt_fold" in n for n in added)
    prior.update(instructions(probe,added))
    for i in range(0,len(names),120):
        actual = instructions(NATIVE,names[i:i+120])
        for name in sorted(actual):
            yield dict(symbol=name,source=77 if name in added else 76,
                       expected_count=prior[name][0],actual_count=actual[name][0],
                       expected=prior[name][1],actual=actual[name][1])


def check():
    rows = read(B/"v78-instructions.csv")
    prior = references()
    assert len(rows)==len({r["symbol"] for r in rows})==484
    # The extracted product helper changed code generation at two K sizes.
    # Pin those differences too. Both arms of the timed experiment use NATIVE.
    changed = {
        2048:"4d9e29e66d434c2374f1231693aaa8ebaa437efbc60c04fa0b41633f840641c6",
        4096:"b911c043170618002de007e1f358ddcbab9af0720fe0ac8c34c1021a52a0b8d6",
    }
    for r in rows:
        name = r["symbol"]
        if r["source"]=="76":
            assert prior.pop(name)==(int(r["expected_count"]),r["expected"])
        else:
            assert r["source"]=="77" and "prompt_fold" in name
        assert int(r["expected_count"])==int(r["actual_count"])>0,name
        assert len(r["actual"])==64
        if r["actual"]!=r["expected"]:
            assert name.startswith("_Z12zippedPromptILi") and r["source"]=="76"
            k = int(name.split("ILi")[1].split("E")[0])
            assert changed.pop(k)==r["actual"] and int(r["actual_count"])==2704
    assert not prior and not changed
    print("478 unchanged, two rescheduled Q8 kernels, four matching probe kernels")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("instructions",list(compare()))
    else:
        assert len(sys.argv)==1
    check()
