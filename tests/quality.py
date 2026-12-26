"""Check captured generations, with a small allow-list for pure interval code."""
import ast, itertools, pathlib, re, random, sys, subprocess, json
D=pathlib.Path('results')
def evaluate(src):
    import typing
    tree=ast.parse(src)
    allowed={'List','Tuple','Iterable','Sequence','Optional','Union'}
    pure={'list':list,'tuple':tuple,'min':min,'max':max,'range':range,'sorted':sorted,'reversed':reversed,
          'len':len,'enumerate':enumerate,'zip':zip,'int':int,'float':float,'set':set,'bool':bool,'dict':dict}
    env={'__builtins__':pure}
    # Permit only the standard __main__ guard with literal setup and
    # assertions. Check the entire resulting AST using the same allow-list.
    if tree.body and isinstance(tree.body[-1],ast.If):
        guard=tree.body.pop()
        assert ast.dump(guard.test)==ast.dump(ast.parse('__name__ == "__main__"',mode='eval').body)
        assert not guard.orelse
        for item in guard.body:
            if isinstance(item,ast.Assign):
                assert len(item.targets)==1 and isinstance(item.targets[0],ast.Name)
                assert item.targets[0].id=='original'
                env['original']=ast.literal_eval(item.value)
            else:
                assert isinstance(item,ast.Assert)
                tree.body.append(item)
    for node in tree.body[:]:
        if isinstance(node,ast.ImportFrom) and node.module=='typing':
            for t in node.names:
                assert t.name in allowed and not t.asname
                env[t.name]=getattr(typing,t.name)
            tree.body.remove(node)
        else:assert isinstance(node,(ast.FunctionDef,ast.Assert,ast.Expr)),type(node)
    for n in ast.walk(tree):
        assert not isinstance(n,(ast.Import,ast.ImportFrom,ast.Global,ast.Nonlocal,ast.ClassDef))
        if isinstance(n,ast.Name):assert not n.id.startswith('_'),n.id
        if isinstance(n,ast.Attribute):assert n.attr in ('append','sort','copy','extend','pop','reverse','add','fromkeys'),n.attr
        if isinstance(n,ast.FunctionDef):assert not n.decorator_list
    exec(compile(tree,'generated','exec'),env)
    if 'unique' in env and 'merge_intervals' not in env:
        rng=random.Random(33)
        for _ in range(100):
            x=[rng.randint(-9,9) for j in range(rng.randrange(30))]
            expected=list(dict.fromkeys(x))
            assert list(env['unique'](x))==expected
        print("100 independent deduplication cases passed, included asserts",sum(isinstance(x,ast.Assert) for x in ast.walk(tree)))
        return
    merge=env['merge_intervals']
    rng=random.Random(741)
    for i in range(100):
        pairs=[tuple(sorted([rng.randint(-9,10),rng.randint(-8,12)])) for _ in range(i%10)]
        orig=pairs.copy()
        actual=[tuple(x) for x in merge(pairs)]
        expected=[]
        for a,b in sorted(orig):
            if expected and expected[-1][1]>=a:
                left,right=expected.pop()
                expected.append((left,max(right,b)))
            else:expected.append((a,b))
        assert actual==expected and orig==pairs,(orig,actual,expected)
    print('100 integer cases passed, included asserts',sum(isinstance(x,ast.Assert) for x in ast.walk(tree)))
    fractional=[(0.25,0.5),(0.75,1.5)]
    print('fractional probe', [tuple(t) for t in merge(fractional.copy())]==fractional)
def read(name):
    return (D/name/'log.txt').read_text(encoding='utf-8',errors='replace').splitlines()
def select(name,field):
    return [x[len(field):].strip() for x in read(name) if x.startswith(field)]
def compare():
    ids=[int(i) for i in re.findall(r' I\s+(\d+) ->',(D/'ref.log').read_text())]
    assert ids==list(map(int,(D/'base.log').read_text().splitlines()[0].split()[1:]))
    answer=(D/'ref.out').read_text().split(' [end of text]')[0].strip()
    assert answer==(D/'base.out').read_text().strip()
    print('Reference matches native prompt IDs and square completion')
    for name in ('target','mtp2','branch-gpu','branch-cpu','branch-mtp'):
        if not (D/name/'identity.json').is_file():continue
        logits=[p.read_bytes() for p in sorted((D/name).glob('logits*'))]
        assert len(logits) in (4,5) and logits[0]!=logits[1]
        assert all(t==logits[i%2] for i,t in enumerate(logits))
        gen=select(name,'generated_ids')
        assert all(t==gen[i%2] for i,t in enumerate(gen))
        if name in ('branch-cpu','branch-mtp'):assert gen==select('branch-gpu','generated_ids')
        print(name,len(logits),'branch logs and greedy sequences bit exact')
    expected=select('target','generated_ids')[0].split()
    for name in ('fast-short','batch-1','sanity'):
        if (D/name).exists():
            outputs=select(name,'generated_ids')
            assert outputs and all(s.split()==expected for s in outputs)
            print(name,len(outputs),'match greedy fixture')
    for count in (2,4):
        code=(D/f'batch-{count}'/'out.txt')
        if not code.exists():continue
        lines=code.read_text().splitlines()
        for j in range(count):
            tokens=[s.split(' ')[1] for s in lines if s.startswith(f'{j} ')]
            assert tokens==expected*4,(j,len(tokens))
        print(count,'streams match target')
    if (D/'mixed-4'/'identity.json').exists() and json.loads((D/'mixed-4'/'identity.json').read_text()).get('code')==0:
        lines=(D/'mixed-4/out.txt').read_text().splitlines()
        for j in range(4):
            expected=select(f'peer-{j-1}' if j else 'batch-1','generated_ids')[0].split()
            tokens=[s.split(' ')[1] for s in lines if s.startswith(f'{j} ')]
            assert tokens==expected*2,(j,len(tokens))
        print('4 distinct independent streams matched isolated controls twice')
    if (D/'pairs.csv').exists():
        import csv
        pairs=list(csv.DictReader(open(D/'pairs.csv')))
        assert all(x['same']=='True' for x in pairs)
        print(len(pairs),'measured pairs identical visible IDs')
    if (D/'code150-fast'/'identity.json').exists() and json.loads((D/'code150-fast'/'identity.json').read_text()).get('code')==0:
        base=select('code150','generated_ids')[0]
        assert all(g==base for g in select('code150-fast','generated_ids'))
        assert select('code150','prompt_ids')==select('code150-fast','prompt_ids')
        print('150K initial and tuned prompt and output IDs identical')
    for mode in ('embedded','q8'):
        if (D/('draft-'+mode)).exists():
            assert select('draft-'+mode,'generated_ids')==select('draft-off','generated_ids')
            print('sampled target and',mode,'token IDs match')
    for name in ('code-short','code150','code150-fast','code32-repeat','code200'):
        if not (D/name/'identity.json').exists():continue
        if json.loads((D/name/'identity.json').read_text()).get('code')!=0:continue
        lines=(D/name/'out.txt').read_text(encoding='utf-8')
        blocks=re.findall(r'[\x60]{3}(?:python|py)?\s*\n(.*?)[\x60]{3}',lines,re.S)
        if not blocks:
            if ('def merge_intervals' in lines or 'def unique' in lines) and chr(96)*3 not in lines:
                marker=lines.strip().splitlines()[0]
                blocks=[marker+body for body in lines.strip().split(marker)[1:]]
            else:
                print(name,'no complete fenced Python block');continue
        print(name,'code blocks',len(blocks),'key hits',lines.count('730619'),flush=True)
        for block in dict.fromkeys(x.strip() for x in blocks):
            p=subprocess.run([sys.executable,'-I',__file__,'check'],input=block,text=True,capture_output=True,timeout=5)
            print('checked',p.returncode,p.stdout.strip() if p.returncode==0 else p.stderr[-280:])
if __name__=='__main__':
    if len(sys.argv)>1:evaluate(sys.stdin.read())
    else:compare()
