"""Launch exactly one local CLI, sample its WDDM process counters and GPU clocks."""
import csv
import ctypes as c,subprocess as sp,time,json,hashlib,sys,pathlib,statistics,os,datetime
from ctypes import wintypes as w
P=pathlib.Path
pdh=c.WinDLL('pdh')
class Val(c.Structure):
    _fields_=[('status',w.DWORD),('value',c.c_longlong)]
class Item(c.Structure):
    _fields_=[('name',w.LPWSTR),('v',Val)]
class Counter:
    def __init__(self):
        self.q=w.HANDLE()
        assert not pdh.PdhOpenQueryW(None,0,c.byref(self.q))
        self.cs=[]
        for s in ('Dedicated Usage','Shared Usage'):
            h=w.HANDLE()
            assert not pdh.PdhAddEnglishCounterW(self.q,fr'\GPU Process Memory(*)\{s}',0,c.byref(h))
            self.cs.append(h)
    def sample(self,pid):
        pdh.PdhCollectQueryData(self.q)
        def read(h):
            n=w.DWORD();size=w.DWORD()
            pdh.PdhGetFormattedCounterArrayW(h,0x400,c.byref(size),c.byref(n),None)
            buf=c.create_string_buffer(size.value)
            rc=pdh.PdhGetFormattedCounterArrayW(h,0x400,c.byref(size),c.byref(n),buf)
            if rc:return None
            values=[x.v.value for x in (Item*n.value).from_buffer(buf) if x.name.startswith('pid_%d_'%pid) and x.v.status<=1]
            return sum(values) if values else None
        return [read(h) for h in self.cs]
def smi(*args):return sp.check_output(['nvidia-smi',*args],text=True)
def numeric_samples(folder):
    sample_file = folder/'clocklog.csv'
    columns = 9
    # Keep the complete read-only samples and the original numeric
    # format for existing scripts. One monitor in either configuration.
    with sample_file.open(newline="") as source, (folder/"gpu.csv").open("w",newline="") as dest:
        writer = csv.writer(dest)
        for row in csv.reader(source):
            if len(row) >= columns:
                writer.writerow(row[:columns])

def run(name,opts,on_poll=None):
    folder=P('results')/name
    folder.mkdir()
    exe=P(os.getenv('QWEN_EXE','build/qwen.exe')).resolve()
    cmd=[str(exe),*opts]
    (folder/'before.txt').write_text(smi())
    if int(smi('--query-gpu=memory.free','--format=csv,noheader,nounits'))<23000:raise RuntimeError('GPU busy')
    procs=sp.check_output(['tasklist','/fo','csv','/nh'],text=True,errors='replace')
    active=[x for x in procs.splitlines() if x.lower().startswith(('"llama-','"strata.exe','"ninfer','"qwen.exe','"v2-','"v3-','"v4-','"kvfifo.exe','"attention.exe','"batches.exe','"relocate.exe','"mixer.exe','"experts.exe','"fast.exe','"blockcost.exe','"proposal.exe','"ollama','"lm studio','"nsys.exe','"ncu.exe'))]
    if active:raise RuntimeError(active)
    counter=Counter()
    from host_samples import HostSamples
    fields='timestamp,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm,clocks.mem,pcie.link.gen.current,pcie.link.width.current'
    events = os.getenv("QRAFT_CLOCK_LOG") == "1"
    if events:
        fields += (",pstate,clocks_event_reasons.gpu_idle,clocks_event_reasons.sw_power_cap"
                   ",clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown"
                   ",clocks_event_reasons.hw_power_brake_slowdown,clocks_event_reasons_counters.sw_power_cap"
                   ",clocks_event_reasons_counters.sw_thermal_slowdown"
                   ",clocks_event_reasons_counters.hw_thermal_slowdown"
                   ",clocks_event_reasons_counters.hw_power_brake_slowdown")
        smi("--query-gpu="+fields, "--format=csv,nounits")  # Check support before launching the model.
    info={'args':cmd,'sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),'started':datetime.datetime.now().isoformat()}
    sample_file = folder/("clocklog.csv" if events else "gpu.csv")
    with open(sample_file,'w') as gpu,open(folder/'out.txt','wb') as out,open(folder/'log.txt','wb') as log,open(folder/'wddm.csv','w') as f,open(folder/'host.csv','w',newline='') as host:
        samples=HostSamples(host)
        monitor=sp.Popen(['nvidia-smi','--query-gpu='+fields,'--format=csv,nounits','-lms','500'],stdout=gpu)
        try:
            t=time.perf_counter()
            proc=sp.Popen(cmd,stdout=out,stderr=log,stdin=sp.PIPE if on_poll else None)
            info['pid']=proc.pid
            (folder/'identity.json').write_text(json.dumps(info,indent=2))
            print('seconds,dedicated,shared',file=f)
            while proc.poll() is None:
                if on_poll:
                    on_poll(proc, folder)
                samples.sample(proc,t)
                a,b=counter.sample(proc.pid)
                if a is not None and b is not None:print(time.perf_counter()-t,a,b,sep=',',file=f,flush=True)
                time.sleep(.2)
            info['code']=proc.returncode
            info['wall']=time.perf_counter()-t
        finally:
            if on_poll and 'proc' in locals() and proc.stdin:
                proc.stdin.close()
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
            monitor.terminate();monitor.wait()
            samples.close()
    (folder/'identity.json').write_text(json.dumps(info,indent=2))
    if events:
        numeric_samples(folder)
    (folder/'after.txt').write_text(smi())
    print(info)
    for line in (folder/'log.txt').read_text().splitlines():
        if line.startswith(('run=','error','load_','device_weights')):print(line)
    assert not info['code']
    assert len((folder/'wddm.csv').read_text().splitlines())>1,'no process counters'
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
