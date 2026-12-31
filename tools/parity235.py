"""Final guard-only rebuild parity. Keep separate from the frozen two-order comparison."""
from hashlib import sha256
import json
import re
from dynamic225 import read, ROOT
from review225 import export
from qualification234 import opening
from runs233 import counters
from storage226 import save


def verify(label,control, *, fused_gate=False, expected_fills=None, audit_routes=False, changed_pages=False):
    a,b = ROOT/label,ROOT/control
    def lines(folder):
        info=json.loads((folder/"identity.json").read_text())
        assert info["code"]==0
        log=(folder/"log.txt").read_text().splitlines()
        def select(k):
            return [s for s in log if s.startswith(k)]
        state=select(("cached=","agent_done=","bank_steps=","kv_misses="))
        assert state
        if changed_pages:
            assert expected_fills is not None and len(select("kv_misses="))==len(expected_fills)
            # The caller accounts for page payloads and verifies repeated
            # counters. Cache position, bank step and turn boundaries stay exact.
            state=[s for s in state if not s.startswith("kv_misses=")]
        if expected_fills is not None:
            # A changed eviction policy must account for every changed byte.
            # Retain the step counts and compare everything else as before.
            fills=select("bank_steps=")
            if folder==a:
                assert [s.partition(" ")[2] for s in fills]==expected_fills
            state=[s.partition(" ")[0] if s.startswith("bank_steps=") else s for s in state]
        keys=("run","seed","visible","eos","rounds","proposals","accepted","rollbacks","fallbacks")
        runs=[{k:line[k] for k in keys} for line in
              [dict(re.findall(r"(\w+)=([\d.]+)",s)) for s in select("run=")]]
        settings=[v for v in info["args"][1:] if not v.endswith("-inputs")]
        if audit_routes and folder==a:
            assert settings.count("--audit-experts")==1
            i=settings.index("--audit-experts")
            assert settings[i+1].replace("\\","/")==f"results/{label}-routes.bin"
            del settings[i:i+2]
        if fused_gate and folder==a:
            assert settings.count("--cold-gate")==1 and "--cold-separate" not in settings
            settings[settings.index("--cold-gate")]="--cold-separate"
        return settings,state,runs,select("generated_ids "),select("prompt_ids ")
    left,right=lines(a),lines(b)
    assert left==right
    assert (a/"out.txt").read_bytes()==(b/"out.txt").read_bytes()
    if "-cache" in label:
        assert opening(label)==opening(control)
        for t in range(4):
            assert (a/f"answer-{t}.txt").read_bytes()==(b/f"answer-{t}.txt").read_bytes()
        assert [r["passed"] for r in export([label])]==[r["passed"] for r in export([control])]
    elif "-mail" in label or "-batch" in label:
        assert opening(label)==opening(control)
    else:
        list(read(label))
    info=json.loads((a/"identity.json").read_text())
    return dict(label=label,control=control,sha256=info["sha256"],wall_s=info["wall"],
                answers=len(left[2]),visible=sum(int(t["visible"]) for t in left[2]),
                rollbacks=sum(int(t["rollbacks"]) for t in left[2]),
                ids=sha256("\n".join(left[3]).encode()).hexdigest(),
                state_counters=sha256("\n".join(left[1]).encode()).hexdigest(),
                bytes_sha256=sha256((a/"out.txt").read_bytes()).hexdigest())


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    out=[verify("q235-"+case,"q233-"+case+"-a") for case in ("fixed","cache")]
    save("benchmarks/v235-parity.csv",out)
    save("benchmarks/v235-resources.csv",[counters(r["label"]) for r in out])
    save("benchmarks/v235-fixed.csv",list(read("q235-fixed")))
    save("benchmarks/v235-review.csv",list(export(["q235-cache"])))
