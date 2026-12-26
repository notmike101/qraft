import sqlite3,pathlib,sys
for path in sys.argv[1:]:
    db=sqlite3.connect(path)
    exe=db.execute("select value from META_DATA_CAPTURE where name='PROCESS_0:COMMAND'").fetchone()[0]
    assert exe.replace('\\','/').endswith(('build/qwen.exe','build/probe.exe')),exe
    t=db.execute("select start,end,globalPid from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
    assert t and len(set(x[2] for x in t))==1
    total=t[-1][1]-t[0][0]
    busy=0
    prev=t[0][0]
    gaps=[]
    for a,b,_ in t:
        gaps.append(max(0,a-prev));busy+=max(0,b-max(prev,a));prev=max(prev,b)
    print(path,exe,'kernels',len(t),'window_ms',total/1e6,'kernel_ms',busy/1e6,'no_kernel_ms',sum(gaps)/1e6,'max_gap_ms',max(gaps)/1e6)
    print('copies',db.execute('select copyKind,count(*),sum(bytes),sum(end-start)*1e-6 from CUPTI_ACTIVITY_KIND_MEMCPY group by copyKind').fetchall())
