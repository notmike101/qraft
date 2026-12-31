#!/usr/bin/env python3
"""OpenAI-compatible text transport for Qraft's persistent native worker."""
import argparse
import codecs
import hmac
import json
import math
import os
from pathlib import Path
import secrets
import re
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_BODY = 2 * 1024 * 1024
MODEL = 'qwen4-35b-a3b'

class APIError(Exception):
    def __init__(self, status, message, code='invalid_request_error'):
        super().__init__(message)
        self.status, self.code = status, code

    def body(self):
        kind = {401:'authentication_error',429:'rate_limit_error',503:'server_error'}.get(self.status,'invalid_request_error')
        return {'error':{'message':str(self),'type':kind,'param':None,'code':self.code}}


def _hex(s):
    return s.encode('utf-8').hex() or '-'


def _number(value, minimum, maximum, name, *, integer=False, exclusive_min=False):
    valid = type(value) is int if integer else type(value) in (int,float)
    if not valid or value > maximum or value < minimum or not math.isfinite(value) or (exclusive_min and value == minimum):
        raise APIError(400, f'Invalid {name}')
    return value


def unique_object(pairs):
    result={}
    for key,value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key]=value
    return result


def tool_plan(data):
    """Single forced function. Reject unsupported schemas before taking the worker lock."""
    tools=data.get('tools')
    choice=data.get('tool_choice')
    parallel=data.get('parallel_tool_calls')
    if parallel is not None and type(parallel) is not bool:
        raise APIError(400,'Invalid parallel_tool_calls')
    if parallel:
        raise APIError(400,'Parallel tool calls are unsupported','unsupported_feature')
    if tools is not None and not isinstance(tools,list):
        raise APIError(400,'Expected a list of functions')
    if choice=='none' or (not tools and choice in (None,'auto')):
        return None
    if not tools or len(tools)!=1:
        raise APIError(400,'Supply exactly one forced function','unsupported_feature')
    entry=tools[0]
    if not isinstance(entry,dict) or set(entry)!={'type','function'} or entry['type']!='function':
        raise APIError(400,'Expected a function tool','unsupported_feature')
    fn=entry['function']
    def identifier(x):
        return isinstance(x,str) and re.fullmatch('[a-zA-Z0-9_-]{1,64}',x)
    if not isinstance(fn,dict) or fn.keys()-{'name','description','parameters','strict'} or not identifier(fn.get('name')):
        raise APIError(400,'Invalid function definition')
    name=fn['name']
    if choice in (None,'auto'):
        raise APIError(400,'Automatic tool selection is unsupported. Choose required, named or none.','unsupported_feature')
    if choice!='required' and choice!={'type':'function','function':{'name':name}}:
        raise APIError(400,'Invalid or unmatched tool_choice')
    def require(ok):
        if not ok:
            raise APIError(400,'Expected closed objects with required string or object fields','unsupported_tool_schema')
    require(fn.get('strict',True) is True)
    count=0
    def schema(node,depth):
        nonlocal count
        require(isinstance(node,dict) and isinstance(node.get('description',''),str))
        if depth>1 and node.get('type')=='string':
            require(not node.keys()-{'type','description'})
            return '?'
        require(depth<=8 and node.get('type')=='object' and node.get('additionalProperties') is False)
        require(not node.keys()-{'type','description','properties','required','additionalProperties'})
        props=node.get('properties')
        keys=node.get('required')
        require(isinstance(props,dict) and isinstance(keys,list) and all(identifier(k) for k in keys))
        count+=len(props)
        require(count<=64 and len(props)==len(keys) and set(keys)==set(props))
        return '{'+','.join(json.dumps(key)+':'+schema(sub,depth+1) for key,sub in props.items())+'}'
    require(isinstance(fn.get('description',''),str))
    shape=schema(fn.get('parameters'),1)
    try:
        prompt='Return only the JSON arguments for this required function in property order. '+json.dumps(fn,ensure_ascii=False)
        require(len(prompt.encode('utf-8'))<=16384)
    except UnicodeError:
        raise APIError(400,'Invalid Unicode in function') from None
    return name,shape,prompt,fn['parameters']


def parse_arguments(schema,args):
    def matches(node,obj):
        if node['type']=='string':
            return isinstance(obj,str)
        props=node['properties']
        return isinstance(obj,dict) and list(obj)==list(props) and all(matches(props[k],obj[k]) for k in props)
    obj=json.loads(args,object_pairs_hook=unique_object)
    if not matches(schema,obj):
        raise ValueError()
    json.dumps(obj,ensure_ascii=False).encode('utf-8')
    return obj


def tool_history(data,messages):
    """Validate a single completed call/result pair. Never infer a call from text."""
    def require(ok):
        if not ok:
            raise APIError(400,'Expected one complete assistant call followed by its matching text result',
                           'invalid_tool_history')
    indices=[]
    for i,m in enumerate(messages):
        require(isinstance(m,dict))
        if m.get('role')=='tool' or 'tool_call_id' in m or m.get('tool_calls') is not None:
            indices.append(i)
    if not indices:
        return {}
    if data.get('tool_choice')!='none' or not data.get('tools'):
        raise APIError(400,'Replay the original function with tool_choice none to finish','unsupported_feature')
    require(len(indices)==2 and indices[1]==indices[0]+1)
    i,j=indices
    prior,result=messages[i],messages[j]
    require(prior.get('role')=='assistant' and prior.get('content') in (None,'') and
            not prior.keys()-{'role','content','tool_calls','reasoning','reasoning_content'} and
            all(prior.get(k) in (None,'') for k in ('reasoning','reasoning_content')))
    calls=prior.get('tool_calls')
    require(isinstance(calls,list) and len(calls)==1)
    call=calls[0]
    require(isinstance(call,dict) and set(call)=={'type','id','function'} and call['type']=='function')
    cid=call['id']
    require(isinstance(cid,str) and re.fullmatch('[A-Za-z0-9_-]{1,128}',cid))
    require(set(result)=={'role','tool_call_id','content'} and result['role']=='tool' and
            result['tool_call_id']==cid and isinstance(result['content'],str))
    name,_,_,schema=tool_plan(dict(data,tool_choice='required'))
    fn=call['function']
    require(isinstance(fn,dict) and set(fn)=={'name','arguments'} and fn['name']==name and
            isinstance(fn['arguments'],str))
    try:
        args=parse_arguments(schema,fn['arguments'])
        result['content'].encode('utf-8')
    except (ValueError,RecursionError):
        raise APIError(400,'Invalid arguments or result in tool history','invalid_tool_history') from None
    body=f'\n<function={name}>\n'
    for key,value in args.items():
        text=value if isinstance(value,str) else json.dumps(value,ensure_ascii=False)
        # Reject ambiguous template delimiters rather than silently rewriting arguments.
        require(not re.search(r'<(?:/?(?:parameter|function|tool_call|think)\b|\|)',text))
        body+=f'<parameter={key}>\n{text}\n</parameter>\n'
    return {i:('assistant_call',body+'</function>\n',''),j:('tool',result['content'],'')}


def validated_call(plan,events,limit):
    # Buffer before sending any SSE data. A partial argument is never a call.
    name,_,_,schema=plan
    chunks=[]
    count=None
    invalid=False
    for kind,value in events:
        if kind=='text':
            chunks.append(value)
        elif kind=='end' and count is None:
            reason,count=value
            if reason=='length':
                raise APIError(422,'Incomplete tool arguments','truncated_tool_call')
            invalid |= reason!='tool_calls'
        else:
            invalid=True
    try:
        if invalid or count is None or not 1<=count<=limit:
            raise ValueError()
        args=''.join(chunks)
        parse_arguments(schema,args)
    except (ValueError,UnicodeError,RecursionError):
        raise APIError(422,'Invalid tool arguments','invalid_tool_call') from None
    return {'id':'call_'+secrets.token_hex(12),'type':'function','function':{'name':name,'arguments':args}},count


def validate(data, model, *, with_plan=False):
    if not isinstance(data, dict):
        raise APIError(400,'Request must be a JSON object')
    allowed={'model','messages','max_tokens','max_completion_tokens','temperature','top_p','seed','stop','stream',
             'stream_options','n','user','tools','tool_choice','parallel_tool_calls','frequency_penalty','presence_penalty',
             'response_format','logprobs','top_logprobs','chat_template_kwargs','preserve_thinking',
             'reasoning_effort','enable_thinking','thinking','top_k','min_p','repetition_penalty'}
    unknown=data.keys()-allowed
    if unknown:
        raise APIError(400, 'Unsupported parameters: '+', '.join(sorted(unknown)))
    template=data.get('chat_template_kwargs')
    if template is None: template={}
    if not isinstance(template,dict) or template.keys()-{'preserve_thinking','enable_thinking','thinking','reasoning_effort'}:
        raise APIError(400,'Invalid chat_template_kwargs')
    def setting(names, default, valid):
        values=[source[name] for source in (data,template) for name in names if name in source and source[name] is not None]
        if any(not valid(v) for v in values) or (values and any(v != values[0] for v in values)):
            raise APIError(400,'Invalid or conflicting '+names[0])
        return values[0] if values else default
    effort=setting(('reasoning_effort',),None,lambda v:isinstance(v,str) and v in ('xhigh','high','low','off'))
    thinking=setting(('enable_thinking','thinking'),None,lambda v:type(v) is bool)
    preserve=setting(('preserve_thinking',),True,lambda v:type(v) is bool)
    if thinking is not None and effort is not None and thinking != (effort!='off'):
        raise APIError(400,'Conflicting reasoning_effort and enable_thinking')
    effort=effort or ('off' if thinking is False else 'high')
    if data.get('model') != model:
        raise APIError(404,'Model not found','model_not_found')
    if type(data.get('n',1)) is not int or data.get('n',1) != 1 or data.get('logprobs') or data.get('top_logprobs') or data.get('frequency_penalty',0)!=0 or data.get('response_format') not in (None,{'type':'text'}):
        raise APIError(400,'Unsupported choices, logprobs, frequency penalty or response_format','unsupported_feature')
    messages=data.get('messages')
    if not isinstance(messages,list) or not 1<=len(messages)<=1024:
        raise APIError(400,'messages must be a nonempty array (up to 1024)')
    clean=[]
    history=tool_history(data,messages)
    for i,m in enumerate(messages):
        if i in history:
            clean.append(history[i])
            continue
        if not isinstance(m,dict) or m.get('role') not in ('system','developer','user','assistant') or m.get('tool_calls') or m.get('function_call'):
            raise APIError(400,'Unsupported message role or tool calls')
        content=m.get('content')
        if content is None and m['role']=='assistant': content=''
        if isinstance(content,list):
            if any(not isinstance(p,dict) or p.get('type')!='text' or not isinstance(p.get('text'),str) for p in content):
                raise APIError(400,'Only text content parts are supported')
            content=''.join(p['text'] for p in content)
        if not isinstance(content,str):
            raise APIError(400,'Message content must be text')
        reasoning=m.get('reasoning_content',m.get('reasoning',''))
        if reasoning is None: reasoning=''
        if not isinstance(reasoning,str) or (reasoning and m['role']!='assistant'):
            raise APIError(400,'reasoning_content must be assistant text')
        if m['role']=='assistant': content,reasoning=content.strip(),reasoning.strip()
        try: content.encode('utf-8'); reasoning.encode('utf-8')
        except UnicodeEncodeError: raise APIError(400,'Invalid Unicode in message') from None
        clean.append((m['role'],content,reasoning))
    if 'max_tokens' in data and 'max_completion_tokens' in data and data['max_tokens']!=data['max_completion_tokens']:
        raise APIError(400,'Conflicting token limits')
    limit=_number(data.get('max_completion_tokens',data.get('max_tokens',256)),1,200000,'max_tokens',integer=True)
    off=effort=='off'
    temperature=_number(data.get('temperature',0.7 if off else 1.0),0,2,'temperature')
    top_p=_number(data.get('top_p',0.80 if off else 0.95),0,1,'top_p',exclusive_min=True)
    top_k=max(0,_number(data.get('top_k',20),-1,248320,'top_k',integer=True))
    min_p=_number(data.get('min_p',0.0),0,1,'min_p')
    presence=_number(data.get('presence_penalty',1.5 if off else 0.0),-2,2,'presence_penalty')
    repeat=_number(data.get('repetition_penalty',1.0),0,10,'repetition_penalty',exclusive_min=True)
    seed=_number(data.get('seed',secrets.randbits(32)),0,2**32-1,'seed',integer=True)
    stops=data.get('stop',[])
    if isinstance(stops,str): stops=[stops]
    if stops is None: stops=[]
    if not isinstance(stops,list) or len(stops)>4:
        raise APIError(400,'stop must be a string or an array of up to four strings')
    try:
        if any(not isinstance(s,str) or not s or len(s.encode('utf-8'))>1024 for s in stops):
            raise APIError(400,'Invalid stop sequence')
    except UnicodeEncodeError: raise APIError(400,'Invalid Unicode in stop sequence') from None
    stream=data.get('stream',False)
    if type(stream) is not bool: raise APIError(400,'stream must be boolean')
    options=data.get('stream_options')
    if options is None: options={}
    if not isinstance(options,dict) or options.keys()-{'include_usage'} or type(options.get('include_usage',False)) is not bool or (options and not stream):
        raise APIError(400,'Invalid stream_options')
    plan=tool_plan(data)
    if plan:
        if effort!='off' or stops or limit>2048 or len(clean)>=1024:
            raise APIError(400,'Forced calls require reasoning off, no stop strings and at most 2048 tokens','unsupported_feature')
        clean.insert(0,('system',plan[2],''))
    frame=f'{limit} {temperature} {top_p} {top_k} {min_p} {presence} {repeat} {effort} {int(preserve)} {seed} {len(clean)} {len(stops)}\n'
    if plan:
        frame=frame[:-1]+' TOOL '+_hex(plan[1])+'\n'
    frame+=''.join(f'{role} {_hex(text)} {_hex(reasoning)}\n' for role,text,reasoning in clean)
    frame+=''.join(_hex(s)+'\n' for s in stops)
    result=frame,stream,options.get('include_usage',False)
    return (*result,plan,limit) if with_plan else result


class Worker:
    """One process owns the loaded weights and all CUDA state."""
    def __init__(self, command):
        self.lock=threading.Lock()
        self.dead=False
        self.process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                      text=True,encoding='ascii',bufsize=1)
        try:
            hello=self._read()
            self.history=hello=='READY 2 TOOL HISTORY'
            self.tools=self.history or hello=='READY 2 TOOL'
            if not self.tools and hello!='READY 2': raise RuntimeError('Native worker protocol mismatch; rebuild qraft_worker from this revision')
        except BaseException:
            self.close()
            raise

    def close(self):
        self.dead=True
        if self.process.poll() is None:
            self.process.terminate()
            try: self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill(); self.process.wait()
        for stream in (self.process.stdin,self.process.stdout):
            if stream: stream.close()

    def _read(self):
        if self.dead: raise APIError(503,'Native worker unavailable','worker_unavailable')
        try: line=self.process.stdout.readline()
        except (OSError,UnicodeError,ValueError): line=''
        if not line:
            self.dead=True
            raise APIError(503,'Native worker exited; restart the server','worker_unavailable')
        return line.rstrip('\r\n')

    def _bad(self):
        self.close()
        return APIError(503,'Invalid response from native worker; restart the server','worker_protocol_error')

    def _check_error(self,line):
        if line.startswith('ERROR '):
            try:
                _,code,msg=line.split(' ',2)
                message=bytes.fromhex(msg).decode('utf-8',errors='replace')
            except ValueError: raise self._bad() from None
            if code in ('truncated_tool_call','invalid_tool_call'):
                raise APIError(422,message,code)
            if code=='insufficient_headroom':
                raise APIError(503,message,code)
            if code in ('context_length_exceeded','unsupported_tool_schema'): raise APIError(400,message,code)
            self.close()
            raise APIError(503,message,'worker_error')

    def begin(self,frame):
        self.tool_request=' TOOL ' in frame.splitlines()[0]
        if not self.history and '\nassistant_call ' in frame:
            raise APIError(400,'Worker lacks tool history support','unsupported_feature')
        if self.tool_request and not self.tools:
            raise APIError(400,'Worker lacks constrained decoding','unsupported_feature')
        if self.dead: raise APIError(503,'Native worker unavailable','worker_unavailable')
        try:
            self.process.stdin.write(frame); self.process.stdin.flush()
        except (OSError,ValueError): raise self._bad() from None
        line=self._read(); self._check_error(line)
        try:
            tag,total=line.split()
            if tag!='BEGIN' or int(total)<0: raise ValueError()
            return int(total)
        except ValueError: raise self._bad() from None

    def events(self):
        decoders={kind:codecs.getincrementaldecoder('utf-8')('strict' if self.tool_request else 'replace') for kind in ('text','reasoning')}
        while True:
            line=self._read(); self._check_error(line)
            try:
                if line.startswith(('TOKEN ','REASONING ')):
                    tag,encoded=line.split(' ',1)
                    kind='reasoning' if tag=='REASONING' else 'text'
                    piece=decoders[kind].decode(bytes.fromhex(encoded))
                    if piece: yield kind,piece
                    continue
                tag,reason,count=line.split()
                if tag!='END' or reason not in (('tool_calls',) if self.tool_request else ('stop','length')) or int(count)<0: raise ValueError()
                for kind,decoder in decoders.items():
                    tail=decoder.decode(b'',final=True)
                    if tail: yield kind,tail
                yield 'end',(reason,int(count))
                return
            except ValueError: raise self._bad() from None


def usage(prompt,completion):
    return {'prompt_tokens':prompt,'completion_tokens':completion,'total_tokens':prompt+completion}


class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def log_message(self, fmt, *args):
        # Never log request bodies, headers or API keys. Paths are fixed routes.
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def _json(self,status,body):
        raw=json.dumps(body,ensure_ascii=False,separators=(',',':')).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Content-Length',str(len(raw)))
        self.send_header('Connection','close')
        self.end_headers()
        self.close_connection=True
        self.wfile.write(raw)

    def _guard(self):
        key=self.server.api_key
        if key is not None:
            actual=self.headers.get('Authorization','').encode('utf-8')
            if not hmac.compare_digest(actual,('Bearer '+key).encode('utf-8')):
                raise APIError(401,'Invalid API key','invalid_api_key')

    def do_GET(self):
        try:
            self._guard()
            if self.path=='/v1/models':
                self._json(200,{'object':'list','data':[{'id':self.server.model,'object':'model','created':0,'owned_by':'qraft'}]})
            else: raise APIError(404,'Unknown endpoint','not_found')
        except APIError as e: self._json(e.status,e.body())

    def _read_request(self):
        if self.headers.get('Transfer-Encoding'):
            raise APIError(400,'Chunked request bodies are not supported')
        try: size=int(self.headers.get('Content-Length',''))
        except ValueError: raise APIError(400,'Content-Length required') from None
        if size<1 or size>MAX_BODY: raise APIError(400,'Invalid request size')
        try:
            raw=self.rfile.read(size)
            if len(raw)!=size: raise ValueError()
            return json.loads(raw.decode('utf-8'),object_pairs_hook=unique_object,parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
        except (ValueError,UnicodeError,TimeoutError,RecursionError): raise APIError(400,'Invalid JSON body') from None

    def do_POST(self):
        worker=self.server.worker
        acquired=False
        stream_started=False
        events=None
        try:
            self._guard()
            if self.path!='/v1/chat/completions': raise APIError(404,'Unknown endpoint','not_found')
            frame,stream,include_usage,plan,limit=validate(self._read_request(),self.server.model,with_plan=True)
            acquired=worker.lock.acquire(blocking=False)
            if not acquired: raise APIError(429,'Qraft is busy with another request','engine_busy')
            prompt=worker.begin(frame)
            events=worker.events()
            if plan:
                call,count=validated_call(plan,events,limit)
                events=iter([('end',('tool_calls',count))])
            base={'id':'chatcmpl-'+secrets.token_hex(12),'created':int(time.time()),'model':self.server.model}
            if stream:
                self.send_response(200)
                self.send_header('Content-Type','text/event-stream; charset=utf-8')
                self.send_header('Cache-Control','no-cache')
                self.send_header('Connection','close')
                self.end_headers(); self.close_connection=True; stream_started=True
                def send(delta,finish=None):
                    self._event({**base,'object':'chat.completion.chunk','choices':[{'index':0,'delta':delta,'finish_reason':finish}],**({'usage':None} if include_usage else {})})
                if plan:
                    send({'role':'assistant','tool_calls':[{'index':0,**call}]})
                else:
                    send({'role':'assistant','content':''})
                for event,value in events:
                    if event=='text': send({'content':value})
                    elif event=='reasoning': send({'reasoning_content':value})
                    else:
                        reason,count=value; send({},reason)
                        if include_usage: self._event({**base,'object':'chat.completion.chunk','choices':[],'usage':usage(prompt,count)})
                self._event('[DONE]')
            else:
                text=[]; reasoning=[]
                for event,value in events:
                    if event=='text': text.append(value)
                    elif event=='reasoning': reasoning.append(value)
                    else: reason,count=value
                message={'role':'assistant','content':''.join(text)}
                if plan: message.update(content=None,tool_calls=[call])
                if reasoning: message['reasoning_content']=''.join(reasoning)
                self._json(200,{**base,'object':'chat.completion','choices':[{'index':0,'message':message,'finish_reason':reason}], 'usage':usage(prompt,count)})
        except APIError as e:
            try:
                if stream_started: self._event(e.body())
                else: self._json(e.status,e.body())
            except (OSError,ConnectionError): pass
        except (OSError,ConnectionError,TimeoutError): pass
        finally:
            if events is not None:
                # The native process may still be computing after a client disconnect.
                # Drain under this lock before allowing another request on its pipes.
                try:
                    for _ in events: pass
                except APIError: pass
            if acquired: worker.lock.release()
            self.close_connection=True

    def _event(self, value):
        payload=value if isinstance(value,str) else json.dumps(value,ensure_ascii=False,separators=(',',':'))
        self.wfile.write(('data: '+payload+'\n\n').encode('utf-8'))
        self.wfile.flush()


class Server(ThreadingHTTPServer):
    daemon_threads=True
    def __init__(self, address, model, key, worker):
        self.model,self.api_key,self.worker=model,key,worker
        super().__init__(address,Handler)


def create_server(host,port,model,key,worker):
    if ':' in host:
        class IPv6Server(Server): address_family=socket.AF_INET6
        return IPv6Server((host,port),model,key,worker)
    return Server((host,port),model,key,worker)


def main():
    default_worker=Path(__file__).resolve().parents[1]/'build'/'qraft_worker.exe'
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker',default=str(default_worker))
    p.add_argument('--host',default='127.0.0.1',help='use 0.0.0.0 or LAN interface address to expose on LAN')
    p.add_argument('--port',type=int,default=8080)
    p.add_argument('--model',default=MODEL)
    p.add_argument('--root',default='C:/models/Qwen4-35B-A3B')
    p.add_argument('--ctx',type=int,default=8192)
    p.add_argument('--chunk',type=int,default=64)
    p.add_argument('--no-graph',action='store_true')
    p.add_argument('--api-key-file',type=Path,help='read optional bearer token from file; otherwise use QRAFT_API_KEY')
    a=p.parse_args()
    key=a.api_key_file.read_text(encoding='utf-8').strip() if a.api_key_file else os.environ.get('QRAFT_API_KEY')
    if key is not None and (not key or not key.isascii() or any(c.isspace() for c in key)): p.error('API key must be nonempty ASCII without whitespace')
    if a.host not in ('localhost','127.0.0.1','::1'):
        print('WARNING: network listener is plaintext HTTP; restrict firewall to trusted LAN. '+('Authentication enabled.' if key else 'No API key configured.'),file=sys.stderr)
    # Bind first: a bad port must not launch a costly GPU worker.
    server=create_server(a.host,a.port,a.model,key,None)
    worker=None
    try:
        cmd=[str(Path(a.worker).resolve()),'--root',a.root,'--ctx',str(a.ctx),'--chunk',str(a.chunk)]
        if a.no_graph: cmd.append('--no-graph')
        worker=Worker(cmd); server.worker=worker
        print(f'Qraft listening on {a.host}:{server.server_address[1]} (model {a.model})',file=sys.stderr,flush=True)
        server.serve_forever()
    except KeyboardInterrupt: pass
    finally:
        server.server_close()
        if worker: worker.close()

if __name__=='__main__': main()
