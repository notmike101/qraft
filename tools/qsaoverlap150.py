"""Break down profiled QSA steps to diagnose scheduling of the two streams."""
import pathlib
import sqlite3
import statistics as st
import sys


def trace(name):
    path = pathlib.Path("profiles", name + ".sqlite").resolve()
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    rows = db.execute(
        "select start,end,s.value,streamId from CUPTI_ACTIVITY_KIND_KERNEL k "
        "join StringIds s on s.id=k.shortName order by start"
    ).fetchall()
    samples = []
    for i, r in enumerate(rows):
        if r[2] != "indexProjection":
            continue
        stop = next(j for j in range(i + 1, len(rows)) if rows[j][2] == "attendTile")
        timeline = {key.split("::")[-1]: (a, b, stream) for a, b, key, stream in rows[i:stop]}
        assert timeline["qkvProjection"][2] != timeline["tileHistogram"][2]
        start = timeline["tileHistogram"][0]
        wait = timeline["tileOffsets"][0] - timeline["tileHistogram"][1]
        end = rows[stop][0]
        rope = timeline["rope"][1]
        fill = timeline.get("fill")
        cover = max(0,min(rope,fill[1])-fill[0]) if fill else 0
        samples.append([wait,end-start,rope-start,end-rope,cover,end-r[0]])
    assert len(samples)==40
    print(name, "40 attention regions, microseconds, mean/median/max")
    for label, times in zip(("histogram gap","fork to attention","projection and rope",
                              "wait after rope","overlapped fill","index to attention"),zip(*samples)):
        print(label,*[round(f(times)/1000,3) for f in (st.mean,st.median,max)])


for label in sys.argv[1:]:
    trace(label)
