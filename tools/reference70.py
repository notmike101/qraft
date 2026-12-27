"""One historical v57 witness for the wheel mirror outputs, outside the timing pairs."""
from dataclasses import replace
from datetime import datetime, timedelta
import sys

from basalt70 import save
from incident64 import measure, snapshot
from mirror70 import CASE, RUNS
from opening58 import B, process, read, signatures

NAME = "agent57-wheels-anchor70"
SOURCE = "agent57-cache-packed"
V57 = "99b717d6c6522286a5188feffdcf55c8eac193c1528d3269dca192c402a977a9"
REFERENCE = replace(CASE,runs=[NAME],controls=(SOURCE,),options=(),binary=V57,protected=96)


def matches():
    original,meta = process(NAME)
    _,previous = process(RUNS[-1])
    assert process(SOURCE)[1]["sha256"]==meta["sha256"]==V57
    assert datetime.fromisoformat(meta["started"])>datetime.fromisoformat(previous["started"])+timedelta(
        seconds=previous["wall"])
    root = REFERENCE.frozen.parent
    for label in RUNS:
        fresh,_ = process(label)
        print(label,"equal token IDs",signatures(original,"generated_ids ")==signatures(fresh,"generated_ids "),
              "byte-equal outputs",(original/"out.txt").read_bytes()==(fresh/"out.txt").read_bytes(),
              "identical inputs",snapshot(root/(NAME+"-inputs"))==snapshot(root/(label+"-inputs")))
    return list(measure(NAME,REFERENCE))


def check():
    reference = read(B/"v70-reference.csv")
    assert len(reference)==6
    rows = read(B/"v70-incident.csv")
    for i,a in enumerate(reference):
        assert a["label"]==NAME and a["binary"]==V57
        assert int(a["turn"])==i and int(a["seed"])==16+i and float(a["free_MiB"])>=640
        assert int(a["fallbacks"])==0
        if i==0:
            assert int(a["input"])==195806 and float(a["prefill_s"])>0
        for b in rows[i::6]:
            for key in "history inputs task passed turn seed input added occupied visible eos output_ids answer".split():
                assert a[key]==b[key],(i,key)
    print("v57 histories, tool scores, target IDs, answers, seeds, stops and occupancy agree on all six turns")
    print("reference visible, rounds, accepted, proposed, rollbacks",
          *(sum(int(r[k]) for r in reference) for k in ("visible","rounds","accepted","proposed","rollbacks")))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("reference",matches())
    else:
        assert len(sys.argv)==1
    check()
