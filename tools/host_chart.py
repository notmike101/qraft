"""Static, expandable per-process hardware timelines for the 150K report."""
import csv
import datetime
import json
import re
from html import escape
from statistics import median


def panel(folder):
    meta = json.loads((folder/'identity.json').read_text())
    log = (folder/'log.txt').read_text()
    start = datetime.datetime.fromisoformat(meta['started'])
    wall = meta['wall']
    load = float(re.search('load_ms=([0-9.]+)', log)[1])/1000
    pre = float(re.search('prefill_ms=([0-9.]+)', log)[1])/1000
    with (folder/'host.csv').open() as f:
        host = [[float(z) if z else None for z in r] for r in list(csv.reader(f))[1:]]
    with (folder/'gpu.csv').open() as f:
        gpu = [[(datetime.datetime.strptime(r[0], '%Y/%m/%d %H:%M:%S.%f')-start).total_seconds(),
                *map(float, r[1:])] for r in list(csv.reader(f))[1:]]
    assert len(host)>50 and len(gpu)>50 and host[-1][0]>.9*wall
    cpu = [(y[0], (y[1]-x[1])/(y[0]-x[0])) for x,y in zip(host,host[1:])]
    used = [(x[0],x[2]/2**30) for x in host]
    free = min(x[4] for x in host)/2**30
    name = escape(folder.name)
    ttft = float(re.search('ttft_ms=([0-9.]+)',log)[1])/1000
    sections = [('Loading',0,load),('Prefill',load,load+pre),('Generation',load+ttft,wall-.6)]
    marks = [t for _,t,_ in sections[1:]]
    def plot(title, samples, maximum, units, color, offset):
        points = ' '.join(f'{160+760*t/wall:.2f},{offset+56-54*y/maximum:.2f}'
                          for t,y in samples if 0<=t<=wall)
        bounds = ''.join(f'<path d="M{160+760*t/wall:.2f} {offset}v56" stroke="#97a6b5" stroke-dasharray="3,3"/>'
                         for t in marks)
        peak = max(y for _,y in samples)
        return f"""<text x="0" y="{offset+21}" font-weight="bold">{title}</text>
          <text x="0" y="{offset+42}">{peak:.1f} {units} peak</text>
          <rect x="160" y="{offset}" width="760" height="56" fill="#f2f5f8"/>{bounds}
          <polyline points="{points}" stroke="{color}" stroke-width="1.4" fill="none"/>"""
    tracks = [
        plot('GPU use',[(r[0],r[2]) for r in gpu],100,'%', '#057766',5),
        plot('CPU time',cpu, max(10,max(v for t,v in cpu)), 'cores','#b96f28',72),
        plot('Working set',used,64,'GiB','#405896',139),
    ]
    ticks = ''.join(f'<text x="{160+760*j/5}" y="216" text-anchor="middle">{wall*j/5:.0f}s</text>'
                    for j in range(6))
    rows = ''
    for label,a,b in sections:
        # Avoid setup transitions and the final executable shutdown.
        h = [v for t,v in cpu if a+.3<t<b-.3]
        g = [row for row in gpu if a+.3<row[0]<b-.3]
        if not h or not g:
            continue
        rows += f"""<tr><td>{label}</td><td>{sum(h)/len(h):.2f}</td>
            <td>{median(x[2] for x in g):.0f}%</td><td>{median(x[4] for x in g):.1f}</td>
            <td>{median(x[5] for x in g):.0f}</td></tr>"""
    sweeps = re.search(r'sweep_space=(\d+) sweep_copies=(\d+) sweep_bytes=(\d+)',log)
    payload = ''
    if sweeps:
        space,copies,size = map(int,sweeps.groups())
        payload = f'{space/2**20:.0f} MiB staging space · {copies} whole expert bank uploads · {size/1e9:.2f} GB requested during layer sweeps.'
    return f"""<details><summary><b>{name}</b> · {load:.2f} s load · {pre:.2f} s prefill · {load+ttft:.2f} s load plus TTFT</summary>
      <p>{payload} Minimum available system RAM was {free:.2f} GiB.</p>
      <svg viewBox="0 0 952 226" role="img" aria-label="GPU utilization, process CPU time and memory over the run" style="width:100%;min-width:540px;font:14px system-ui;fill:#24394b">
      {''.join(tracks)}{ticks}</svg>
      <table><thead><tr><th>Phase</th><th>Mean CPU cores</th><th>GPU use</th><th>GPU watts</th><th>SM MHz</th></tr></thead><tbody>{rows}</tbody></table>
      <p><a href="{name}/host.csv">Process samples</a> · <a href="{name}/gpu.csv">GPU samples</a> · <a href="{name}/wddm.csv">WDDM</a></p>
      </details>"""


def charts(folders):
    if not all((d/'host.csv').exists() for d in folders):
        return ''
    return """<section style="overflow:auto"><h2>Hardware timeline</h2>
    <p>Expand either process to see activity over time. Dashed lines approximate the start of prefill and first visible token.
    CPU time is expressed in logical cores. GPU columns are device-wide medians.</p>""" + ''.join(map(panel,folders)) + '</section>'
