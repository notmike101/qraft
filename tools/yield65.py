"""Decompose useful tokens per round on the frozen inputs. This is descriptive, never a scheduler."""
import sys
from opening58 import B, WIDTHS, read


def observe(version,write=False):
    field = {64:"pair_routes",65:"route_window"}[version]
    trials = read(B/f"v{version}-trials.csv")
    log = read(B/f"v{version}-rounds.csv")
    result = []
    stats = {}
    for task in ("fixed","agent"):
        selected = [r for r in trials if r["case"]==task and int(r[field])]
        labels = {r["label"] for r in selected}
        assert len(labels)==2
        rounds = [r for r in log if r["label"] in labels]
        count = sum(int(r["rounds"]) for r in selected)
        n = sum(int(r["visible"])-1 for r in selected)
        assert sum(int(r["rounds"]) for r in rounds)==count
        assert sum((int(r["width"])-1)*int(r["rounds"]) for r in rounds)==sum(int(r["proposals"]) for r in selected)
        assert sum(int(r["accepted"]) for r in rounds)==sum(int(r["accepted"]) for r in selected)
        stats[task] = {}
        for w in WIDTHS:
            items = [r for r in rounds if int(r["width"])==w]
            k = sum(int(r["rounds"]) for r in items)
            matched = sum(int(r["accepted"]) for r in items)
            target = sum(float(r["verify_ms"]) for r in items)
            total = sum(float(r["total_ms"]) for r in items)
            assert k>0 and 0<=matched<=(w-1)*k and 0<target<=total
            # One target token per round plus accepted IDs. EOS and the
            # first visible token of each reply affect the visible metric.
            stats[task][w] = (k/count,1+matched/k)
            result.append(dict(task=task,width=w,rounds=k,share=round(k/count,7),accepted=matched,
                               proposed=(w-1)*k,target_ms=round(target/k,6),round_ms=round(total/k,6),
                               gross_tokens_per_round=round(1+matched/k,6),gross_tps=round(1000*(k+matched)/total,5)))
        stats[task][0] = n/count
        print(task,"visible intervals/round",round(n/count,5),"widths <=2",round(sum(stats[task][w][0] for w in [1,2]),5))
    # Symmetric two-term decomposition of the gross difference. Width
    # choice and proposal quality are correlated. No counterfactual or
    # future labels influence any live choice.
    diff = stats["fixed"][0]-stats["agent"][0]
    mix = within = 0
    for width in WIDTHS:
        f,u = stats["fixed"][width]
        a,v = stats["agent"][width]
        mix += (f-a)*(u+v)/2
        within += (u-v)*(f+a)/2
    print("gap, width mix, within width, endpoint correction",*(round(x,6) for x in
          (diff,mix,within,diff-mix-within)))
    if write:
        from session65 import save
        assert version==65
        save("yield",result)
    if version==65:
        assert [{k:str(v) for k,v in r.items()} for r in result]==read(B/"v65-yield.csv")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("run with assertions enabled")
    observe(65,len(sys.argv)>1)
