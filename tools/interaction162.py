"""Check paired experiments separately. No timing comparisons across builds."""
import sys

from opening58 import B, read
from request_pairs import starts, stream
import trials154
import trials161
import trials162


def check(series=(trials154.PAIRS, trials161.PAIRS, trials162.PAIRS)):
    reference = {}
    for trial in series:
        v = trial.version
        runs = list(starts(trial))
        power = read(B/f"v{v}-power.csv")
        assert len(runs)==len(power)==8
        seen = set()
        for i in range(0,len(runs),2):
            control,test = sorted(runs[i:i+2],key=lambda run:run[2])
            agent,first = control[1],runs[i][2]
            assert test[1]==agent and not control[2] and test[2]
            assert (agent,first) not in seen
            seen.add((agent,first))
            pair = []
            for label,case,on,turns in (control,test):
                for t in turns:
                    assert int(t["eight_chunks"])==1
                    assert int(t.get("stream_narrow",0))==(v in (162,169) or (v==161 and on))
                    assert int(t.get("ten_chunks",0))==(v in (154,162) and on)
                    assert int(t.get("signed_prompt",0))==(v in (149,169) and on)
                    key = case,t["seed"]
                    result = tuple(t[k] for k in ("output_ids_sha256","visible","cached","evaluated","eos",
                                                  "rounds","accepted","proposals","rollbacks","expert_bytes","kv_bytes"))
                    assert result==reference.setdefault(key,result), (label,key)
                s, = (r for r in power if r["label"]==label)
                t = float(turns[0]["prefill_ms"])/1000
                f,e = float(s["mean_mhz"]),float(s["board_kj"])
                assert 0.95*t<float(s["observed_s"])<=t and f>0 and e>0
                pair.append((t,f,e,stream(turns),float(turns[0]["process_s"])))
            (a,fa,ea,sa,wa),(b,fb,eb,sb,wb) = pair
            # Sensitivity only. Assume the entire prefill scales inversely with SM clock.
            print(test[0],f"prefill saved {a-b:+.4f} s, SM {fb-fa:+.2f} MHz, "
                  f"time x clock {100*(b*fb/(a*fa)-1):+.3f}%, energy {100*(eb/ea-1):+.3f}%, "
                  f"stream {sb-sa:+.3f} tok/s, process saved {wa-wb:+.4f} s")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["169"]):
        raise SystemExit("Enable assertions. Optionally select 169 for signed and streaming.")
    if sys.argv[1:]:
        import trials149
        import trials169
        check((trials149.PAIRS,trials161.PAIRS,trials169.PAIRS))
    else:
        check()
