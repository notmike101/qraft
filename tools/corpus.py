"""Reproducible mixed source fixture. Reads a fixed allow-list, never environment data."""
from pathlib import Path
import hashlib, json
files=sorted(Path('src').glob('*'))+sorted(Path('tests').glob('*.cu'))+[
    Path('tests/oracle.py'),Path('CMakeLists.txt'),Path('refs/LICENSE'),
    *sorted(p for p in Path('refs').glob('*.hip') if p.name!='qwen4_engine.hip'),Path('refs/prefix_cache.h')]
data={p:p.read_text(encoding='utf-8') for p in files}
manifest={p.as_posix():hashlib.sha256(x.encode()).hexdigest() for p,x in data.items()}
# Rotate the order of complete files on each pass and preserve the MIT notice.
with open('results/corpus.txt','w',encoding='utf-8',newline='\n') as out:
    for j in range(6):
        print('// Review pass',j+1,file=out)
        print(data[Path('refs/LICENSE')],file=out)
        for p in files[j:]+files[:j]:
            print('// FILE',p.as_posix(),file=out)
            print(data[p],file=out)
manifest['corpus']=hashlib.sha256(Path('results/corpus.txt').read_bytes()).hexdigest()
Path('results/corpus.json').write_text(json.dumps(manifest,indent=2))
