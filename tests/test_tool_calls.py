"""Model-free POST tests through the HTTP handler without opening a listener."""
from io import BytesIO
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import openai_server as api


def request(**overrides):
    schema={"type":"object","properties":{"value":{"type":"string"}},
            "additionalProperties":False,"required":["value"]}
    fn={"name":"inspect","parameters":schema,"strict":True}
    return dict({"model":api.MODEL,"messages":[{"role":"user","content":"Use inspect with value pine."}],
                 "tools":[{"type":"function","function":fn}],"tool_choice":"required",
                 "reasoning_effort":"off","max_tokens":32,"temperature":0,"seed":16},**overrides)


class Stub:
    def __init__(self,events):
        self.lock=threading.Lock()
        self.starts=0
        self.sequence=events

    def begin(self,frame):
        self.frame=frame
        self.starts+=1
        return 17

    def events(self):
        yield from self.sequence


def post(worker,data):
    raw=json.dumps(data).encode()
    # Use the production request parser, response headers, SSE and cleanup.
    h=api.Handler.__new__(api.Handler)
    h.server=SimpleNamespace(worker=worker,model=api.MODEL,api_key=None)
    h.rfile=BytesIO(raw)
    h.wfile=BytesIO()
    h.headers={"Content-Length":str(len(raw))}
    h.path="/v1/chat/completions"
    h.request_version="HTTP/1.1"
    h.requestline="POST /v1/chat/completions HTTP/1.1"
    h.command="POST"
    h.do_POST()
    head,body=h.wfile.getvalue().split(b"\r\n\r\n",1)
    status=int(head.split()[1])
    if b"text/event-stream" not in head:
        return status,json.loads(body)
    lines=body.decode().split("\n\n")
    if lines[-2:]!=["data: [DONE]",""]:
        raise AssertionError("stream was not closed")
    return status,[json.loads(line[6:]) for line in lines[:-2]]


class Tests(unittest.TestCase):
    def test_required_single_object(self):
        w=Stub([("text",'{"value":"pi'),("text",'ne"}'),("end",("tool_calls",32))])
        status,r=post(w,request())
        self.assertEqual((status,r["usage"]["completion_tokens"]),(200,32))
        first=r["choices"][0]
        self.assertEqual(first["finish_reason"],"tool_calls")
        self.assertIsNone(first["message"]["content"])
        call,=first["message"]["tool_calls"]
        self.assertEqual(call["function"],{"name":"inspect","arguments":'{"value":"pine"}'})
        self.assertIn(" TOOL ",w.frame)
        self.assertEqual(w.starts,1)
        self.assertFalse(w.lock.locked())

    def test_named_nested_stream(self):
        choice={"type":"function","function":{"name":"inspect"}}
        req=request(tool_choice=choice,stream=True,stream_options={"include_usage":True})
        req["tools"][0]["function"]["parameters"]["properties"]["value"]=request()["tools"][0]["function"]["parameters"]
        obj={"value":{"value":'nested } " \\ \n 🌲'}}
        w=Stub([("text",json.dumps(obj)),("end",("tool_calls",19))])
        status,events=post(w,req)
        self.assertEqual(status,200)
        delta,finish,usage=events
        call,=delta["choices"][0]["delta"]["tool_calls"]
        self.assertEqual(call["index"],0)
        self.assertEqual(json.loads(call["function"]["arguments"]),obj)
        self.assertEqual(finish["choices"][0]["finish_reason"],"tool_calls")
        self.assertEqual(usage["usage"]["completion_tokens"],19)

    def test_none_preserves_ordinary_text(self):
        text='{"value":"pine"} more text'
        w=Stub([("reasoning","hidden"),("text",text),("end",("stop",19))])
        status,r=post(w,request(tool_choice="none",reasoning_effort="high"))
        self.assertEqual(status,200)
        self.assertNotIn(" TOOL ",w.frame)
        self.assertEqual(r["choices"][0]["message"],{"role":"assistant","content":text,"reasoning_content":"hidden"})

    def test_incomplete_invalid_and_multi_call_fail_closed(self):
        for answer in ('{}','{"value":4}','{"value":"a","extra":"b"}','{"value":',
                       '{"value":"a","value":"b"}','{"value":"a"}{}','{"value":"a"} prose',
                       '{"value":"\\ud800"}'):
            w=Stub([("text",answer),("end",("tool_calls",8))])
            status,r=post(w,request(stream=True))
            self.assertEqual((status,r["error"]["code"]),(422,"invalid_tool_call"))
            self.assertEqual(w.starts,1)
            self.assertFalse(w.lock.locked())

    def test_no_partial_success(self):
        for events,code in (([("text","{"),("end",("length",32))],"truncated_tool_call"),
                            ([("reasoning","x"),("text",'{"value":"ok"}'),("end",("tool_calls",6))],"invalid_tool_call"),
                            ([("text",'{"value":"ok"}'),("end",("tool_calls",33))],"invalid_tool_call")):
            status,r=post(Stub(events),request(stream=True))
            self.assertEqual((status,r["error"]["code"]),(422,code))

    def test_reject_unsupported_before_worker(self):
        w=Stub([])
        for args in (dict(tool_choice="auto"),dict(tool_choice=None),dict(tools=[]),dict(parallel_tool_calls=True),
                     dict(tool_choice={"type":"function","function":{"name":"bad"}}),dict(stop=["}"]),
                     dict(max_tokens=2049),dict(reasoning_effort="high"),dict(response_format={"type":"json_object"})):
            self.assertEqual(post(w,request(**args))[0],400)
        for override in ({"type":"array"},{"additionalProperties":True},{"required":[]},{"pattern":"x"},
                         {"properties":{"value":{"type":"integer"}}}):
            req=request()
            req["tools"][0]["function"]["parameters"].update(override)
            self.assertEqual(post(w,req)[1]["error"]["code"],"unsupported_tool_schema")
        self.assertEqual(w.starts,0)


if __name__=="__main__":
    unittest.main()
