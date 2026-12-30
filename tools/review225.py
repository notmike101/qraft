"""Export review turns with prompt, output, identity and timing evidence."""
import csv
import hashlib
import json
from pathlib import Path
import sys


def export(names):
    for name in names:
        root = Path("results")/name
        info = json.loads((root/"identity.json").read_text())
        assert info["code"]==0
        stats = json.loads((root/"agent.json").read_text())
        assert stats["input_tokens"]==192574 and stats["source_files"]==74
        log = (root/"log.txt").read_text().splitlines()
        ids = [s for s in log if s.startswith("generated_ids ")]
        def sha(data):
            return hashlib.sha256(data).hexdigest()
        with (root/"turns.csv").open() as f:
            turns = list(csv.DictReader(f))
        assert len(turns)==4
        print(name,*(stats[k] for k in ("prefill_s","pooled_visible_tps","followup_request_tps","all_visible","wall_s")),
              [t["passed"] for t in turns])
        for turn,line in zip(turns,ids,strict=True):
            assert float(turn["free_MiB"])>=640 and len(line.split())==int(turn["visible"])+1
            i = int(turn["turn"])
            yield dict(name=name,sha256=info["sha256"],load_ms=stats["load_ms"],
                       prefill_s=stats["prefill_s"],wall_s=stats["wall_s"],
                       pooled_tps=stats["pooled_visible_tps"],followup_tps=stats["followup_request_tps"],
                       ids_sha256=sha(line.encode()),output_sha256=sha((root/f"answer-{i}.txt").read_bytes()),
                       **turn)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    rows = list(export(sys.argv[2:]))
    with open(sys.argv[1],"x",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
