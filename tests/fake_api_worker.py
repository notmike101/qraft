"""Protocol fixture, never used by the production server."""
import sys
import time
print('READY', flush=True)
for line in sys.stdin:
    max_tokens, temperature, top_p, seed, nmsg, nstop = line.split()
    messages = [sys.stdin.readline().strip().split(' ', 1) for _ in range(int(nmsg))]
    stops = [sys.stdin.readline().strip() for _ in range(int(nstop))]
    content = bytes.fromhex(messages[-1][1]).decode() if messages[-1][1] != '-' else ''
    if content == 'too_long':
        print('ERROR context_length_exceeded ' + 'too many tokens'.encode().hex(), flush=True)
        continue
    print('BEGIN 7', flush=True)
    if content == 'immediate_eos':
        print('END stop 1', flush=True)
        continue
    if content == 'slow':
        time.sleep(0.5)
    for value in (b'\xe2', b'\x82\xac', content.encode()):
        print('TOKEN ' + value.hex(), flush=True)
    print('END stop 3', flush=True)
