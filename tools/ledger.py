"""Measured and analytical limits. SI bandwidth, byte-exact storage."""
import json,csv,math,collections,pathlib,re
P=pathlib.Path('results')
rows=list(csv.DictReader(open(P/'weights.csv')))
hot=[t for t in rows if t['role'] not in ['embedded','external','ple_table','embedding']]
def size(t):return int(t['bytes'])
def params(t):return math.prod(map(int,t['shape'].split('x')))
def active(t):return 32 if t['role']=='experts' else 1
def matrix(t):return 'x' in t['shape'] and 'conv1d' not in t['tensor']
sums=collections.defaultdict(lambda:[0,0,0,0])
for t in hot:
    r=sums[t['role']]
    r[0]+=size(t)
    r[1]+=size(t)//active(t)
    r[2]+=2*params(t)//active(t) if matrix(t) else 0
    r[3]+=(size(t)+255)//256*256
def write(name,head,data):
    with open(P/(name+'.csv'),'w',newline='') as f:
        out=csv.writer(f);out.writerow(head);out.writerows(data)
totals=[sum(x) for x in zip(*sums.values())]
write('active',['role','packed','active_bytes','matrix_flop','allocated'],[[k,*v] for k,v in sums.items()]+[['total',*totals]])
print('packed, active, matrix_flop, aligned',*totals)
state=4*(30*32*128*128+30*8192*3+8192*9+11*512)
def arena(cap,batch,mtp=False):
    # Device allocation, includes allocator slack, scratch and per-layer cache.
    stride=(cap+3)//4
    return state+batch*(306004+2308+4*(stride+16*33*258))+(10+mtp)*(2048*cap+256*stride)+3*2**20
def layers(h):
    return sum(size(t) for t in hot if t['role']=='experts' and int(t['tensor'].split('.')[1])<h)
def mem(cap,chunk,streams,mtp,stage,cache):
    reserve=streams*arena(cap,chunk,mtp)+stage*210*2**20+cache*(state+2*2**20)
    if mtp:reserve+=state+chunk*24576*4+8192*4+3*248320*4+2**20
    weights=totals[3]+(sum((size(t)+255)//256*256 for t in rows if t['role']=='embedded') if mtp else 0)
    h=next((i for i in range(13) if reserve+weights-layers(i)+640*2**20<=24465375232),None)
    return [cap,chunk,streams,int(mtp),int(stage),int(cache),reserve,weights,h,layers(h) if h!=None else None,reserve+weights-layers(h) if h!=None else None]
write('capacity',['ctx','chunk','streams','mtp2','stage','checkpoint','arena_reserve','all_weights','mapped_layers','mapped_bytes','planned_device'],[mem(c,b,s,m,g,k) for c,b,g in [(1024,16,False),(33280,256,True),(150512,512,True),(200512,512,True),(230512,512,True),(1048576,512,True)] for s in (1,2,4) for m in (False,True) for k in (False,True)])
probe=(P/'probe.txt').read_text()
hbm=float(re.search(r'stream .*?us ([\d.]+)',probe)[1])*1e9
pcie=float(re.search(r'H2D 67108864 .*?us ([\d.]+)',probe)[1])*1e9
def predict(n,h,b):
    # Distinct minimum bytes. Scores assume one write and two radix passes plus two more passes and compaction.
    groups=n//4
    sel=4*min(groups,512)+n%4
    index=10*groups*(256+6*4) if groups>512 else 0
    kv=10*(2048*sel+2048+64)
    recurrent=2*state/b
    host=layers(h)
    dense=totals[1]-sums['experts'][1]-(sums['head'][1] if b>1 else 0)
    # Decode unique weights. Prefill reuses dense across b, experts across repeats.
    active=totals[1] if b==1 else dense/b+sums['experts'][1]
    h2d=(host/32 if b==1 else host/b)+2308
    traffic=active+index+kv+recurrent
    flops=totals[2]-(sums['head'][2] if b>1 else 0)+5*30*32*128*128+10*(sel*16*256*4+(groups*4*128*2 if groups>512 else 0))
    return [n,b,h,int(active),int(recurrent),int(kv),int(index),int(h2d),int(flops),round(traffic/hbm*1e3,4),round(h2d/pcie*1e3,4),round(min(hbm/traffic,pcie/h2d),2)]
write('roofline',['occupied','chunk','host_layers','weight_bytes','recurrent_bytes','kv_bytes','index_bytes','host_bytes','flop','memory_ms','transfer_ms','optimistic_overlap_tps'],[predict(n,h,b) for n,h,b in [(36,0,1),(36,1,1),(32768,3,1),(32768,3,256),(150000,9,1),(150000,9,512),(200000,12,1),(200000,12,512),(230000,12,1),(230000,12,512)]])
print('recurrent',state)
for c in (1024,33280,150512,200512):print(mem(c,16 if c==1024 else 512,1,False,c!=1024,True))
