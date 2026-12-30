"""Exact mask check and two independent starts in each order, same Q5_K_M executable."""
from pathlib import Path
import os
import sys

from mail251 import result, run, root, save

binary=Path("build/q5m256/spec150.exe")
starts={"check":"compare","scan-a":"0","index-a":"1","index-b":"1","scan-b":"0"}


def observe(key,launch=False):
    mode=starts[key]
    label="q256-"+key
    if launch:
        os.environ["QRAFT_TOOL_INDEX"]=mode
        run("tool",binary=binary,label=label)
    row=result("tool",label=label)
    ref=result("tool")
    folder=root/label
    signature=("generated_ids ","cached=","widths_123468 ","bank_steps=","kv_misses=","agent_done=")
    lines=(folder/"log.txt").read_text().splitlines()
    old=(root/"q251-tool"/"log.txt").read_text().splitlines()
    assert f"tool_index={int(mode!='0')} compare_mask={int(mode=='compare')}" in lines
    assert any(s.startswith("agent_tokens=195398 ") for s in lines)
    assert any(s.startswith("ple_mode=mapped ") for s in lines)
    assert [s for s in lines if s.startswith(signature)]==[s for s in old if s.startswith(signature)]
    for field in ("bytes_sha256","ids_sha256","run","seed","visible","eos","rounds","accepted",
                  "proposals","rollbacks","fallbacks","passed"):
        assert row[field]==ref[field],field
    assert row["passed"] and row["min_available_GiB"]>=16
    return dict(start=key,after_first_ms=float(row["ready_ms"])-float(row["ttft_ms"]),**row)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    if sys.argv[1:]:
        print(observe(sys.argv[1],True))
    else:
        rows=[observe(key) for key in starts]
        assert len(set(r["sha256"] for r in rows))==1
        save("benchmarks/v256-mail.csv",rows)
