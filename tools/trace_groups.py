"""Check captured process identity and measure kernel spans, including overlap."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import sqlite3
import sys


CATEGORIES = {
    'Expert products': 'upActivation singleGate jointDown rowDown panelDown pairedDown pairedRoutes dualRoutes tiledGate weighted swiglu matrixExpert',
    'Routing': 'warpRouter routerDot routePanel route lookupBank compactDot distribute scheduleTails census',
    'Matrix products': 'gdnInput outputProjection qkvProjection indexProjection verifyMatrix panelQ8 jointPanel splitOutput packedMatrix packInputs gemv pleRows floatPanel',
    'HC': 'teamDown parallelMix mixRows blockMix blockInjectNorm wideDown injectPack downVector laneHC injectTile norm mix inject activate',
    'QSA': 'pageHistogram pageOffsets pageGather attendTile combine scoreGroups indexPanel registerSelect prepareIndex rope pool score scoreTiles parallelSelect',
    'DeltaNet and convolution': 'prepareOne prepareJournal delta bankDelta gated prepare convolution pleGate',
    'Output and sample': 'packedHead signedHead wideSix tileHead candidates',
    'Bank and KV cache': 'loadPackedBank copyPlanes resolveBlock fill',
    'Missing gates and fills': 'coldGate',
    'Draft': 'draftTile Kernel2 dotScores groupDots gatherValues windowDots normalizeWindow windowValues combineValues rms cast splitKreduce_kernel rotate conv shortlist mergeRuns gate publishAccepted stageAccepted embed'
}
CATS = {k:category for category,keys in CATEGORIES.items() for k in keys.split()}


def summarize(tag):
    path = Path('profiles') / tag
    identity = json.loads(path.with_suffix('.hash').read_text(encoding='utf-8-sig'))
    exe = Path(identity['Path'])
    if hashlib.sha256(exe.read_bytes()).hexdigest() != identity['Hash'].lower():
        raise ValueError('binary changed since recording')
    db = sqlite3.connect(path.with_suffix('.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
    (cmd,) = db.execute("SELECT value FROM META_DATA_CAPTURE WHERE name='PROCESS_0:COMMAND'").fetchone()
    if exe.name not in cmd:
        raise ValueError((exe,cmd))
    rows = list(db.execute("""SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
                            JOIN StringIds s ON s.id=k.shortName ORDER BY k.start"""))
    if not rows:
        raise ValueError('empty capture')
    print(tag,cmd,len(rows),'kernels')
    times,counts = Counter(),Counter()
    cursor = rows[0][0]
    busy = 0
    for start,end,symbol in rows:
        busy += max(0,end-max(cursor,start))
        cursor = max(cursor,end)
        cat = 'Draft' if symbol.startswith('ampere_s16816gemm_bf16') else CATS.get(symbol,'Other')
        times[cat] += end-start
        counts[cat] += 1
    span = cursor-rows[0][0]
    print('span ms',round(span/1e6,3),'kernel active',round(busy/1e6,3),
          'no kernel',round((span-busy)/1e6,3),'overlap',round((sum(times.values())-busy)/1e6,3))
    for cat,n in times.most_common():
        print(cat,counts[cat],round(n/1e6,3),'ms',round(100*n/sum(times.values()),2),'% of summed kernel time')
    for symbol in ('dotScores','groupDots','gatherValues','windowDots','windowValues','normalizeWindow'):
        elapsed = [end-start for start,end,name in rows if name==symbol]
        if elapsed:
            print(symbol,len(elapsed),'calls',round(sum(elapsed)/1e6,3),'ms')
    for kind,n,size,ns in db.execute("""SELECT copyKind,count(*),sum(bytes),sum(end-start)
                                         FROM CUPTI_ACTIVITY_KIND_MEMCPY GROUP BY copyKind"""):
        print('copyKind',kind,n,'copies',size,'bytes',round(ns/1e6,4),'ms')
    db.close()


if __name__=='__main__':
    for tag in sys.argv[1:]:
        summarize(tag)
