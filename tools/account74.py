"""Disjoint wall time for equally long openings, including all smaller expert dispatches."""
import sys
from opening58 import B, read
from session71 import BASE as PRIOR
from session74 import BASE
from sweep74 import save
from thermal69 import SHAPES as PREVIOUS, shapes, products, check_products
import timeline71

VERSIONS = {71: PRIOR,74: BASE}
SHAPES = (*PREVIOUS[:4],("panelProjection",64,816,1),("matrixExpert",64,1632,1))


def classify(symbol):
    # The leftover 256-position dispatches and first two layers share
    # a 512-capacity route list. Preserve them when comparing total cost.
    if "RouteGroups<(int)512>" in symbol:
        if "distribute<" in symbol or "scheduleTails<" in symbol:
            return "single_lists"
        if "matrixExpert<" in symbol and "(int)512," in symbol:
            return "single_down"
        assert any(k in symbol for k in ("matrixExpert<","routedTile<","stageGate<","activateDown<")),symbol
        return "single_gate"
    if "RouteGroups<(int)1536>" in symbol:
        if "distribute<" in symbol or "scheduleTails<" in symbol:
            return "route_lists"
        if "matrixExpert<" in symbol:
            assert "(int)512," in symbol
            return "down"
        assert "fusion_window::" in symbol or "stageGate<" in symbol,symbol
        return "gate_panel"
    return timeline71.family(symbol)


def check(versions=VERSIONS,report=74,parts_by_version=((71,4),(74,6)),compact_down=(),quad_gate=()):
    timeline71.check(versions,report)
    check_products(report)
    results = read(B/f"v{report}-timeline.csv")
    for v,parts in parts_by_version:
        data = [r for r in results if int(r["version"])==v]
        total = 0
        for span in read(B/f"v{v}-sweeps.csv"):
            n = int(span["chunks"])
            large = n//parts*38
            single = 2*n+n%parts*38
            assert parts*large+single==40*n
            subset = {r["family"]:r for r in data if r["start_token"]==span["start_token"]}
            down = 3 if v in compact_down else 2
            gate = 7 if v in quad_gate else 6
            expected = dict(gate_panel=gate*large,route_lists=2*large,down=down*large,single_gate=8*single,
                            single_lists=2*single,single_down=2*single)
            for key,count in expected.items():
                assert int(subset[key]["calls"])==count,(v,key,subset[key]["calls"],count)
            ns = sum(int(subset[k]["wall_ns"]) for k in expected)
            total += ns
            print(v,span["start_token"],n,large,single,"ms/chunk",round(ns/n/1e6,3))
        print(v,"exclusive all routed products and list kernels s",round(total/1e9,5))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("timeline",list(timeline71.compute(VERSIONS,classify)))
        save("periods",list(shapes(BASE,SHAPES)))
        save("products",list(products(BASE,74)))
    else:
        assert len(sys.argv)==1
    check()
