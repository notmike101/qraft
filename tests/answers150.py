"""Recover each emitted answer independently from its IDs and check code behavior."""
from pathlib import Path
import sys,subprocess,json,re,gguf
root=Path('results')
import argparse
ap=argparse.ArgumentParser()
ap.add_argument("--gguf",type=Path,help="first GGUF shard for the tested tokenizer")
ap.add_argument("names",nargs="+")
args=ap.parse_args()
path=args.gguf or Path(json.loads((root/'hashes.json').read_text())[0]['Path'])
reader=gguf.GGUFReader(str(path))
tokens=reader.fields['tokenizer.ggml.tokens']
inv={}
extra=256
for i in range(256):
    c=i if 33<=i<=126 or 161<=i<=172 or i>=174 else extra
    extra+=int(c==extra)
    inv[chr(c)]=i
def piece(i):
    raw=bytes(tokens.parts[tokens.data[i]])
    if i>=248044:return raw
    return bytes(inv[c] for c in raw.decode())
for name in args.names:
    path=root/name
    lines=(path/'log.txt').read_text().splitlines()
    ids=[list(map(int,x.split()[1:])) for x in lines if x.startswith('generated_ids')]
    decoded=[b''.join(piece(i) for i in row) for row in ids]
    output=(path/'out.txt').read_bytes()
    assert b''.join(s+b'\n' for s in decoded)==output.replace(b'\r\n',b'\n')
    for i,data in enumerate(decoded):
        s=data.decode('utf-8','replace')
        (path/f'answer-{i}.txt').write_text(s,encoding='utf-8')
        found=re.findall(r'\x60{3}(?:py|python)?\s*\n(.*?)\x60{3}',s,re.S)
        code=found[0] if found else s
        proc=subprocess.run([sys.executable,'-I','tests/quality.py','check'],input=code,encoding='utf-8',
                            capture_output=True,timeout=5)
        if proc.returncode:
            import ast
            # A generated assertion may itself be incorrect. Also test the
            # unmodified function without relying on the generated assertions.
            definitions=[n for n in ast.parse(code).body if isinstance(n,(ast.ImportFrom,ast.FunctionDef))]
            src=ast.unparse(ast.Module(body=definitions,type_ignores=[]))
            alone=subprocess.run([sys.executable,'-I','tests/quality.py','check'],input=src,encoding='utf-8',
                                 capture_output=True,timeout=5)
            print('independent function check',name,i,alone.returncode,alone.stdout.strip(),alone.stderr[-160:])
        print(name,i,len(ids[i]),'key',bool(re.search(r'(?m)^#.*730619',s)),
              proc.stdout.strip().replace('\n',' ') if not proc.returncode else proc.stderr[-220:].strip())
