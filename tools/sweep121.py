"""Separate the exposed gate intervals from the rest of each complete sweep."""
import sys

from opening58 import B, read
from sweep108 import unprofiled
from trials121 import PAIRS


def trace(version=121):
    rows = read(B/f"v{version}-timeline.csv")
    if version in (209,218,219,220):
        rows += [r for r in read(B/"v147-timeline.csv") if r["version"]=="147"]
    groups = {"gate":("gate_panel",),"down":("down",),"q8":("q8",),
              "attention":("attention","index_2","select"),
              "parallel":("concurrent_kernels",),"empty":("no_kernel",)}
    if version in (131,133,137,142,143,147,148,149,154,161,162,169,179,192,209,218,219,220):
        groups["attention"]=("attention",)
        groups["selection"]=("index_2","select")
    print("Exclusive seconds including concurrent copies. All columns after span partition it.")
    print("version start     span",*groups,"other")
    control, = {int(r["version"]) for r in rows if int(r["version"])!=version}
    for v in (control,version):
        total = [0]*(len(groups)+2)
        def show(token,values):
            print(v,token,*(round(t/1e9,5) for t in values))
        for s in read(B/f"v{v}-sweeps.csv"):
            token = s["start_token"]
            times = {r["family"]:int(r["wall_ns"]) for r in rows
                     if int(r["version"])==v and r["start_token"]==token}
            assert sum(times.values())==int(s["span_ns"])
            values = [int(s["span_ns"])]
            for names in groups.values():
                values.append(sum(times.pop(k) for k in names))
            values.append(sum(times.values()))
            assert sum(values[1:])==values[0]
            show(token,values)
            total = [x+y for x,y in zip(total,values,strict=True)]
        show("total",total)


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["trace"],["131"],["131","trace"],["133"],["133","trace"],["137"],["137","trace"],["142"],["142","trace"],["143"],["143","trace"],["147"],["147","trace"],["148"],["148","trace"],["149"],["149","trace"],["154"],["154","trace"],["161"],["161","trace"],["162"],["162","trace"],["169"],["169","trace"],["179"],["179","trace"],["192"],["192","trace"],["209"],["209","trace"],["218"],["218","trace"],["219"],["219","trace"],["220"],["220","trace"]):
        raise SystemExit("Enable assertions. Use trace for just the profiles.")
    if "220" in sys.argv:
        from trials220 import PAIRS
    elif "219" in sys.argv:
        from trials219 import PAIRS
    elif "218" in sys.argv:
        from trials218 import PAIRS
    elif "209" in sys.argv:
        from trials209 import PAIRS
    elif "192" in sys.argv:
        from trials192 import PAIRS
    elif "179" in sys.argv:
        from trials179 import PAIRS
    elif "169" in sys.argv:
        from trials169 import PAIRS
    elif "162" in sys.argv:
        from trials162 import PAIRS
    elif "161" in sys.argv:
        from trials161 import PAIRS
    elif "154" in sys.argv:
        from trials154 import PAIRS
    elif "149" in sys.argv:
        from trials149 import PAIRS
    elif "148" in sys.argv:
        from trials148 import PAIRS
    elif "147" in sys.argv:
        from trials147 import PAIRS
    elif "143" in sys.argv:
        from trials143 import PAIRS
    elif "142" in sys.argv:
        from trials142 import PAIRS
    elif "137" in sys.argv:
        from trials137 import PAIRS
    elif "133" in sys.argv:
        from trials133 import PAIRS
    elif "131" in sys.argv:
        from trials131 import PAIRS
    trace(PAIRS.version)
    if "trace" not in sys.argv:
        unprofiled(PAIRS)
