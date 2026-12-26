"""Time budget for the observed round count at the two speed thresholds."""
import csv
import sys
from pathlib import Path

records = []
for name in sys.argv[1:]:
    with (Path('results') / name / 'timings.csv').open() as f:
        records.extend({k: float(v) for k, v in row.items()} for row in csv.DictReader(f))
assert len(records) == 12
n = sum(x['visible']-1 for x in records)
rounds = sum(x['rounds'] for x in records)
elapsed = sum(x['visible_ms'] for x in records)
print('intervals',n,'rounds',rounds,'observed ms/round',elapsed/rounds,
      'budget at 305.351 tok/s',1000*n/rounds/305.351)
for k in ['draft_ms','verify_ms','sample_ms','rollback_ms','commit_ms']:
    ms = sum(x[k]*x['rounds'] for x in records)/rounds
    print(k,ms,'share of first-last time',round(ms*rounds/elapsed,4))
print('max ms/round at 300 tok/s on least productive stream',
      min(1000*(x['visible']-1)/x['rounds']/300 for x in records))
print('Phase times include terminal EOS work. Visible intervals stop at the last visible token.')
