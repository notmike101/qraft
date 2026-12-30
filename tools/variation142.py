"""Quantify v131 run-to-run variation and sensitivity to the observed SM clocks."""
from statistics import mean, stdev
import sys

from opening58 import B, read
from request_pairs import starts
import trials131
import trials133
import trials137
import trials142
import trials143
import trials147
import trials148
import trials149


def report(series,reference=131):
    controls = {False:[], True:[]}
    fingerprints = {}
    for trial in series:
        v = trial.version
        runs = list(starts(trial))
        power = read(B/f"v{v}-power.csv")
        assert len(runs)==len(power)==8
        for i in range(0,8,2):
            control, test = sorted(runs[i:i+2],key=lambda run:run[2])
            agent = control[1]
            assert test[1]==agent and not control[2] and test[2]
            samples = []
            for label,case,on,turns in (control,test):
                row = turns[0]
                ids = [r["output_ids_sha256"] for r in turns]
                assert ids==fingerprints.setdefault(case,ids)
                stats, = (r for r in power if r["label"]==label)
                t = float(row["prefill_ms"])/1000
                f = float(stats["mean_mhz"])
                energy = float(stats["board_kj"])
                assert row["case"]==stats["case"] and f>0 and energy>0
                assert 0.95*t<float(stats["observed_s"])<=t
                samples.append((t,f,energy))
                # The first series introduces the reference settings.
                if on==(v==reference):
                    assert int(row["pair_values"])==1
                    if reference==147:
                        assert int(row["eight_chunks"])==1
                        if v==220:
                            from isa220 import BINARY
                            assert trial.binary==BINARY and all(int(row[k[2:].replace("-","_")])==0 for k in trial.flags)
                        elif v==219:
                            from isa218 import BINARY
                            assert trial.binary==BINARY and all(int(row[k[2:].replace("-","_")])==0 for k in trial.flags)
                        elif v==218:
                            from isa218 import BINARY
                            assert trial.binary==BINARY and all(int(row[k])==0 for k in ("paired_experts","lane_delta_64","lane_delta"))
                        elif v==209:
                            from isa209 import BINARY
                            assert trial.binary==BINARY and int(row["paired_experts"])==0
                        elif v==192:
                            from isa192 import BINARY
                            assert trial.binary==BINARY and int(row["reuse_prefill"])==0
                        elif v==179:
                            from isa179 import BINARY
                            assert trial.binary==BINARY and int(row["parity_prompt"])==0
                        elif v==154:
                            from isa154 import BINARY
                            assert trial.binary==BINARY and int(row["ten_chunks"])==0
                        else:
                            assert trial.binary==trials147.BINARY
                    controls[case].append((t,f))
            if v==reference:
                continue
            (a,fa,ea),(b,fb,eb) = samples
            # Stress the interpretation by assuming all wall time scales
            # inversely with clock. This is not an adjusted benchmark score.
            print(test[0],f"saved {a-b:+.4f} s, SM {fb-fa:+.2f} MHz, "
                  f"prefill x mean clock {100*(b*fb/(a*fa)-1):+.3f}%, "
                  f"observed board energy {100*(eb/ea-1):+.3f}%")
    for agent,data in controls.items():
        assert len(data)==2*len(series)
        times,clocks = zip(*data)
        print("review" if agent else "fixed",len(data),f"v{reference} starts")
        for label,values in (("seconds",times),("MHz",clocks)):
            print(label,"min/mean/max/sample SD",*(round(op(values),4) for op in (min,mean,max,stdev)))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["143"],["147"],["148"],["149"],["154"],["179"],["192"],["209"],["218"],["219"],["220"]):
        raise SystemExit("Enable assertions. Use 143 or 147 for six-chunk controls, 148, 149, 154, 179, 192, 209, 218, 219 or 220 for eight.")
    if sys.argv[1:] in (["179"],["192"],["209"],["218"],["219"],["220"]):
        import trials154
        import trials179
        import isa154
        import isa179
        isa154.check()
        isa179.check()
        series=[trials147.PAIRS,trials148.PAIRS,trials149.PAIRS,trials154.PAIRS,trials179.PAIRS]
        if sys.argv[1:] in (["192"],["209"],["218"],["219"],["220"]):
            import trials192
            import isa192
            isa192.check()
            series.append(trials192.PAIRS)
        if sys.argv[1:] in (["209"],["218"],["219"],["220"]):
            import trials209
            import isa209
            isa209.check()
            series.append(trials209.PAIRS)
        if sys.argv[1:] in (["218"],["219"],["220"]):
            import trials218
            import isa218
            isa218.check()
            series.append(trials218.PAIRS)
        if sys.argv[1:] in (["219"],["220"]):
            import trials219
            series.append(trials219.PAIRS)
        if sys.argv[1:]==["220"]:
            import trials220, isa220
            isa220.check()
            series.append(trials220.PAIRS)
        report(series,147)
        sys.exit()
    if sys.argv[1:]==["154"]:
        import trials154
        from isa154 import check
        check()
        report([trials147.PAIRS,trials148.PAIRS,trials149.PAIRS,trials154.PAIRS],147)
        sys.exit()
    if sys.argv[1:]==["149"]:
        report([trials147.PAIRS,trials148.PAIRS,trials149.PAIRS],147)
        sys.exit()
    if sys.argv[1:]==["148"]:
        report([trials147.PAIRS,trials148.PAIRS],147)
        sys.exit()
    series = [t.PAIRS for t in (trials131,trials133,trials137,trials142)]
    if sys.argv[1:]:
        series.append(trials143.PAIRS)
    if sys.argv[1:]==["147"]:
        series.append(trials147.PAIRS)
    report(series)
