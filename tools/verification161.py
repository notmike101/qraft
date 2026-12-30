"""Compare verification costs and actual streaming on matched full requests."""
from statistics import mean
import sys

from opening58 import B,read
from request_pairs import starts,stream,follow
from trials161 import PAIRS


def main(series=PAIRS):
    runs = list(starts(series))
    widths = read(B/f"v{series.version}-rounds.csv")
    assert len(runs)==8
    for i in range(0,8,2):
        (base,agent,off,old),(test,other,on,new) = sorted(runs[i:i+2],key=lambda x:x[2])
        assert agent==other and not off and on
        assert len(old)==len(new)==(4 if agent else 6)
        for a,b in zip(old,new,strict=True):
            assert all(a[k]==b[k] for k in ("seed","rounds","accepted","proposals","rollbacks",
                       "visible","output_ids_sha256","expert_bytes","kv_bytes","eos"))
        def by_width(label):
            return {(int(r["run"]),int(r["width"])):r for r in widths if r["label"]==label}
        left,right = by_width(base),by_width(test)
        assert left.keys()==right.keys()
        assert all(left[k][v]==right[k][v] for k in left for v in ("rounds","accepted"))
        def delta(w):
            return sum(float(left[k]["verify_ms"])-float(right[k]["verify_ms"])
                       for k in left if k[1] in w)
        def timing(rows):
            return sum(float(r["last_ms"])-float(r["ttft_ms"]) for r in rows)
        print(test,"saved ms verify1 / 2 / wider / stream",*(round(t,3) for t in (
              delta((1,)),delta((2,)),delta((3,4,6,8)),timing(old)-timing(new))))
        print("stream by reply ms",*(round(timing([a])-timing([b]),3) for a,b in zip(old,new)))
        print("rates control to test",round(stream(old),4),round(stream(new),4))
        if agent:
            print("follow rates",round(follow(old[1:]),4),round(follow(new[1:]),4))
    for agent in (False,True):
        for on in (False,True):
            selected = [label for label,a,o,_ in runs if a==agent and o==on]
            print("review" if agent else "fixed",int(on),"mean verify ms by width",
                  *(round(mean(sum(float(r["verify_ms"]) for r in widths if r["label"]==name and
                    int(r["width"])==w) for name in selected),3) for w in (1,2,3,4,6,8)))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["162"],["169"],["179"],["192"],["209"],["218"],["219"],["220"]):
        raise SystemExit("Enable assertions. Optionally select 162, 169, 179, 192, 209, 218, 219 or 220.")
    if sys.argv[1:]==["220"]:
        from trials220 import PAIRS as paired
        main(paired)
    elif sys.argv[1:]==["219"]:
        from trials219 import PAIRS as paired
        main(paired)
    elif sys.argv[1:]==["218"]:
        from trials218 import PAIRS as paired
        main(paired)
    elif sys.argv[1:]==["209"]:
        from trials209 import PAIRS as paired
        main(paired)
    elif sys.argv[1:]==["192"]:
        from trials192 import PAIRS as reuse
        main(reuse)
    elif sys.argv[1:]==["179"]:
        from trials179 import PAIRS as parity
        main(parity)
    elif sys.argv[1:]==["169"]:
        from trials169 import PAIRS as signed
        main(signed)
    elif sys.argv[1:]:
        from trials162 import PAIRS as combined
        main(combined)
    else:
        main()
