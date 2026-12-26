"""Check equal work and predicted PCIe demand on a fresh 192K live session."""
import json
from pathlib import Path
from compare16 import process,signatures
from demand21 import read,simulate

if not __debug__: raise RuntimeError("enable assertions")
seq,slots,cost,budget,observed,prior,hist=read("agent21-demand")
p=(prior+.001*hist)/1.001
ref=None
for label,protected in [("agent22-pages",96),("agent22-pages16",16)]:
    root,meta=process(label)
    data=json.loads((root/"agent.json").read_text())
    flags=meta["args"][1:]
    idx=flags.index("--expert-keep")+1
    assert int(flags[idx])==data["protected_per_layer"]==protected
    flags[idx]="keep"
    folder=Path(flags[flags.index("--agent-session")+1])
    flags[flags.index("--agent-session")+1]="history"
    inputs={f.name:f.read_bytes() for f in folder.iterdir() if f.is_file()}
    work=signatures(root,("generated_ids ","agent_done=","cached=","widths_123468 ","kv_misses=","relocate ","sweep_space=","ranked_banks "))
    rows=[dict(k.split("=") for k in l.split()) for l in signatures(root,"run=")]
    totals=[tuple(int(r[k]) for k in ("seed","visible","eos","rounds","proposals","accepted","rollbacks","fallbacks")) for r in rows]
    assert len(totals)==4 and sum(t[1] for t in totals)==4515
    sig=(meta["sha256"],flags,inputs,work,totals,(root/"out.txt").read_bytes())
    if ref is None: ref=sig
    assert ref==sig
    assert data["expert_capacity"]==slots.sum() and data["min_reported_free_MiB"]>=640
    counts=simulate(seq,slots,p,protected)
    spent=counts@cost
    for i,t in enumerate(data["turns"]):
        assert counts[2*i:2*i+2].sum()==t["misses"]
        assert spent[2*i:2*i+2].sum()==t["expert_bytes"]
        print(label,i,"known bytes",spent[2*i],"verification bytes",spent[2*i+1],"turn misses",t["misses"])
    print(label,"input GB",spent[::2].sum()/1e9,"verify GB",spent[1::2].sum()/1e9,
          "all GB",spent.sum()/1e9,"misses",counts.sum())
    print("prefill",data["prefill_s"],"visible tok/s",data["pooled_visible_tps"],"follow-ups",
          data["followup_wait_s"]+data["followup_reply_s"],"s, waiting",data["followup_wait_s"])
print("Matched executable, flags apart from protection, input/tool history, IDs, rendered bytes, widths, rollbacks, KV and all predicted per-turn fill totals.")

