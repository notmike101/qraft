"""Offline prompt lookup comparison. Only earlier positions can supply a proposal."""
from pathlib import Path
import csv
from collections import Counter, defaultdict

from compare16 import process, signatures
from compare19 import check


def load():
    log = Path("results/v39-draw.csv")
    check(["v38-three", "v39-draw"], False, "--audit-draws", "draw", (str(log),))
    ref, _ = process("v4-v38-live-three-a")
    root, _ = process("v39-draw")
    assert signatures(ref, "generated_ids ") == signatures(root, "generated_ids ")
    tokens = [list(map(int, line.split()[1:])) for line in signatures(root, "generated_ids ")]
    prompt = list(map(int, signatures(ref, "prompt_ids ")[0].split()[1:]))
    assert len(prompt) == 150000
    data = [[] for _ in tokens]
    with log.open() as f:
        for run, pos, mass, hit, width, *cols in csv.reader(f):
            stream = data[int(run)]
            assert int(pos) == len(stream) and len(cols) == 10
            stream.append(tuple(map(int, (hit, width, cols[7], cols[8]))))
    prices = Counter()
    counts = Counter()
    with Path("benchmarks/v38-widths.csv").open() as f:
        for row in csv.DictReader(f):
            if row["label"].startswith("v4-v38-live-three-"):
                w = int(row["width"])
                prices[w] += float(row["total_ms"])
                counts[w] += int(row["rounds"])
    assert sum(counts.values()) == 1090
    return prompt, tokens, data, {k: prices[k] / v for k, v in counts.items()}


def lookup(prompt, output):
    # One local index per answer. No completed reply survives into a new request.
    # A two-token key finds candidates. Longest suffix wins, with most recent tie.
    seen = defaultdict(list)
    seq = prompt.copy()
    for i in range(1, len(seq)):
        seen[seq[i-1], seq[i]].append(i)
    copies = []
    for token in output:
        seq.append(token)
        key = seq[-2], seq[-1]
        best, draft = 0, []
        for end in reversed(seen[key][-128:]):
            score = 2
            while end >= score and seq[end-score] == seq[-score-1] and score < 32:
                score += 1
            if score > best:
                best, draft = score, seq[end+1:end+8]
        copies.append((best, draft))
        seen[key].append(len(seq) - 1)
    return copies


def replay(tokens, data, copies, prices, threshold, width, saving):
    total = 0.
    uses = accepted = 0
    rounds = 0
    for answer, audit, proposals in zip(tokens, data, copies, strict=True):
        i = 0
        assert len(answer) == len(audit)
        while i < len(answer):
            hit, w, actual, keep = audit[i]
            match, draft = proposals[i]
            if match >= threshold and len(draft) >= width - 1:
                w = width
                hit = 0
                while hit < w-1 and i+1+hit < len(answer) and answer[i+1+hit] == draft[hit]:
                    hit += 1
                uses += 1
                accepted += hit
                total -= saving
            if threshold > 32:
                assert (actual, keep) == (w, min(w, hit+1))
            rounds += 1
            total += prices[w]
            i += min(w, hit+1)
    if threshold > 32:
        assert rounds == 545
    return total, uses, accepted


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    prompt, tokens, data, prices = load()
    prep = [lookup(prompt, t) for t in tokens]
    base = replay(tokens, data, prep, prices, 33, 8, 0.)[0]
    print(f"Estimated baseline for six replies {base:.2f} ms")
    # Optimistic assumption. Credit the entire average draft stage on every
    # lookup hit and charge no CPU search or deferred feature preparation.
    print("match_length width uses accepted estimated_ms_saved")
    for length in (3, 4, 6, 8, 12, 16):
        for width in (4, 6, 8):
            t, n, a = replay(tokens, data, prep, prices, length, width, 1.630)
            print(length, width, n, a, round(base - t, 2))
