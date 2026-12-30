"""Four fresh v147 reviews with the same executable, varying idle time only."""
import csv
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from time import monotonic,sleep

from session59 import idle
from tiles94 import save as write
from trials62 import validate
import trials209


def save(table,rows):
    write(210,table,rows)


WAITS = (90,0,0,90)
RUNS = [(f"agent147-cache-idle210{suffix}",True,False) for suffix in "abcd"]
CONTROL = replace(trials209.PAIRS,version=210,runs=RUNS,writer=save)
FIELDS = "temperature.gpu,fan.speed,power.draw,clocks.sm,utilization.gpu,memory.free,power.limit"


def prepare(label):
    delay = WAITS[[name for name,_,_ in RUNS].index(label)]
    path = Path(f"results/v210-{label}-idle.csv")
    idle()
    with path.open("x",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["label","requested_s","elapsed_s",*FIELDS.split(",")])
        start = monotonic()
        while True:
            raw = subprocess.check_output(["nvidia-smi","--query-gpu="+FIELDS,
                                          "--format=csv,noheader,nounits"],text=True)
            assert len(raw.splitlines())==1
            vals = [float(x) for x in raw.split(",")]
            elapsed = monotonic()-start
            writer.writerow([label,delay,round(elapsed,6),*vals])
            f.flush()
            assert vals[-2]>=23000 and vals[-1]==350 and vals[-3]<=5
            if elapsed>=delay:
                break
            sleep(min(5,delay-elapsed))
    idle()


def validate_one(label):
    run = next(item for item in RUNS if item[0]==label)
    print(validate(*run,CONTROL)[0]["prefill_ms"])


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    if sys.argv[1:2]==["prepare"] and len(sys.argv)==3:
        prepare(sys.argv[2])
    elif len(sys.argv)==2:
        validate_one(sys.argv[1])
    else:
        raise SystemExit("Use a label or prepare LABEL")
