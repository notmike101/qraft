"""Reproduce the CLI coding campaign. Keep the existing reference and each raw cell."""
import argparse, pathlib, sys, os, json, hashlib
from bench import run
P=pathlib.Path
def launch():
    ap=argparse.ArgumentParser()
    ap.add_argument('label')
    ap.add_argument('--length',type=int,default=150000)
    ap.add_argument('--chunk',type=int,default=512)
    ap.add_argument('--runs',type=int,default=6)
    ap.add_argument('--cap',type=int,default=512)
    ap.add_argument('--start',type=int,default=16)
    ap.add_argument('--control',action='store_true')
    ap.add_argument('--tuned',action='store_true',help='Use the fast150 profile and 256-token chunks')
    ap.add_argument('--preset', choices=['phase150','joint150','square150','page150','warp150','scatter150','paired150','stripes150'], help='Run a 256-token preset from tools/')
    ap.add_argument('--greedy',action='store_true')
    ap.add_argument('--dump-first',action='store_true')
    ap.add_argument('--route-trace',action='store_true')
    ap.add_argument('--save',action='store_true')
    ap.add_argument('--load',action='store_true')
    ap.add_argument('--no-anchor',action='store_true')
    a,extra=ap.parse_known_args()
    if a.preset:
        if a.tuned or a.control:ap.error('use only one of --preset, --tuned and --control')
        a.chunk=256
        extra=P(__file__).with_name(a.preset+'.args').read_text().split()+extra
    if a.tuned:
        if a.control:ap.error('--control and --tuned are mutually exclusive')
        a.chunk=256
        extra=P(__file__).with_name('fast150.args').read_text().split()+extra
    if a.control:
        exe=P('build/v2-control.exe').resolve()
        assert hashlib.sha256(exe.read_bytes()).hexdigest()=='46110bacf4fb35362e697908040802ac82c9923de3aa7102922b450f07784056'
        os.environ['QWEN_EXE']=str(exe)
    prompt=json.loads(P('results/code150-fast/identity.json').read_text())['args'][-1]
    opts=['--ctx','150512','--occupied',str(a.length),'--chunk',str(a.chunk),'--graph',
          '--reuse','--stage','--grouped','--warp-select','--argmax','--gather']
    if not a.no_anchor: opts+=['--anchor','-1']
    opts+=['--tokens',str(a.cap),'--runs',str(a.runs)]
    if not a.greedy: opts+=['--sample','--seed',str(a.start)]
    opts+=['--prompt',prompt]
    folder=P('results')/a.label
    if a.dump_first:opts+=['--dump',str(folder/'head.f32')]
    if a.route_trace:opts+=['--locality',str(folder/'access-')]
    if a.load or a.save:
        assert a.load != a.save
        opts+=['--bench-load' if a.load else '--bench-save',f'results/prefix-{a.length}.bin']
    run(a.label,opts+extra)
if __name__=='__main__':launch()