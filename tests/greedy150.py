"""Compare the long-context greedy regression to the prior full run."""
from pathlib import Path
import sys
from check150 import get
name = sys.argv[1]
prompt, ids, runs = get(name)
old = Path('results/code150-fast/log.txt').read_text().splitlines()
assert prompt == next(line for line in old if line.startswith('prompt_ids '))
gold = next(line for line in old if line.startswith('generated_ids '))
assert all(row == gold for row in ids) and ids
assert all(row['eos'] == '1' and row['visible'] == '342' for row in runs)
print('exact 150000 prompt IDs, 342 greedy output IDs and EOS across', len(ids), 'runs')
