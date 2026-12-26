"""Offline audit of archived agent dashboards, raw IDs, request times and paths."""
from pathlib import Path
from html.parser import HTMLParser
import re
import json
import statistics
import math


class Audit(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.counts = {}

    def handle_starttag(self, tag, attrs):
        self.counts[tag] = self.counts.get(tag, 0) + 1
        if tag == "a":
            self.links.append(dict(attrs)["href"])


def dashboard(path, sessions=False):
    page = Audit()
    page.feed(path.read_text(encoding="utf-8"))
    if sessions:
        for tag, number in (("article",3), ("details",12), ("tr",15)):
            assert page.counts[tag] == number, (path,tag)
    for link in page.links:
        assert (path.parent/link).is_file(), link
    print("links checked",path,len(page.links))


def session(run):
    folder = Path("results") / run
    data = json.loads((folder/"agent.json").read_text())
    raw = (folder/"log.txt").read_text().splitlines()
    times = [list(map(float,l.split()[1:])) for l in raw if l.startswith("visible_ms ")]
    ids = [list(map(int,l.split()[1:])) for l in raw if l.startswith("generated_ids ")]
    assert len(times)==len(ids)==4
    assert all(len(t)==len(i) for t,i in zip(times,ids))
    intervals = sum(len(t)-1 for t in times)
    rate = 1000 * intervals / sum(t[-1]-t[0] for t in times)
    assert math.isclose(data["pooled_visible_tps"],rate)
    assert math.isclose(data["followup_ttft_median_ms"],statistics.median(t[0] for t in times[1:]))
    assert math.isclose(data["followup_wait_s"]+data["followup_reply_s"],sum(t[-1] for t in times[1:])/1000)
    assert math.isclose(data["visible_intervals_per_round"],intervals/sum(t["rounds"] for t in data["turns"]))
    print(run,len(times),"requests",intervals+4,"tokens",round(rate,3),"tok/s")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    for label in ("agent15-report-b","agent15-cache-b","agent15-async-a","agent16-cache","agent16-window"):
        session(label)
    for label in ("agent15","agent16","v16-group"):
        dashboard(Path("results")/(label+".html"),label.startswith("agent"))
    for path in ("AGENT_BENCH.md","GROUP150.md"):
        for link in re.findall(r"\]\(([^)]+)\)",Path(path).read_text(encoding="utf-8")):
            assert Path(link).is_file(),link
        print("links checked",path)
