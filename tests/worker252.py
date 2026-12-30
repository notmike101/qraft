"""Exercise the native worker and HTTP handler in memory. No listener or tool execution."""
from hashlib import sha256
import csv
import json
from pathlib import Path
import subprocess
import time

from test_tool_calls import api, post, request


def main():
    path=Path("build/api252/qraft_worker.exe")
    digest=sha256(path.read_bytes()).hexdigest()
    rows=[]
    def record(case,req):
        started=time.perf_counter()
        status,reply=post(worker,req)
        duration=time.perf_counter()-started
        count=0
        body=""
        if status!=200:
            finish=reply["error"]["code"]
        elif isinstance(reply,list):
            delta,end,usage=reply
            finish=end["choices"][0]["finish_reason"]
            call,=delta["choices"][0]["delta"]["tool_calls"]
            assert call["index"]==0 and call["function"]["name"]=="inspect"
            body=call["function"]["arguments"]
            count=usage["usage"]["completion_tokens"]
        else:
            result,=reply["choices"]
            finish=result["finish_reason"]
            count=reply["usage"]["completion_tokens"]
            message=result["message"]
            if finish=="tool_calls":
                assert message["content"] is None and "reasoning_content" not in message
                call,=message["tool_calls"]
                assert call["function"]["name"]=="inspect"
                body=call["function"]["arguments"]
            else:
                assert "tool_calls" not in message
                body=message["content"]
        free=int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free",
                 "--format=csv,noheader,nounits"],text=True).strip())
        rows.append(dict(case=case,binary=digest,status=status,finish=finish,count=count,
                         response_sha256=sha256(body.encode()).hexdigest(),wall_s=duration,free_MiB=free))
        print(case,status,finish,count,round(duration,3),free,flush=True)
        assert free>=640
        return status,finish,count,body

    worker=api.Worker([str(path),"--ctx","1024","--chunk","64"])
    try:
        assert worker.tools
        ordinary=record("plain",request(tool_choice="none"))
        assert ordinary[0]==200 and ordinary[1] in ("stop","length")
        first=record("required",request())
        assert first[:2]==(200,"tool_calls") and json.loads(first[3])=={"value":"pine"}
        n=first[2]
        assert n>1
        assert record("short",request(max_tokens=n-1))[:2]==(422,"truncated_tool_call")
        assert record("exact",request(max_tokens=n))==first
        named={"type":"function","function":{"name":"inspect"}}
        assert record("stream",request(tool_choice=named,stream=True,stream_options={"include_usage":True}))==first
        assert record("plain_again",request(tool_choice="none"))==ordinary
    finally:
        worker.close()
        with open("benchmarks/v252-worker.csv","x",newline="") as out:
            if rows:
                w=csv.DictWriter(out,fieldnames=rows[0].keys(),lineterminator="\n")
                w.writeheader()
                w.writerows(rows)


if __name__=="__main__":
    if not __debug__ or Path("benchmarks/v252-worker.csv").exists():
        raise SystemExit("Use a fresh destination with assertions enabled")
    main()
