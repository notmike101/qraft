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


def validate(data, model):
    if not isinstance(data, dict):
        raise APIError(400,'Request must be a JSON object')
    allowed={'model','messages','max_tokens','max_completion_tokens','temperature','top_p','seed','stop','stream',
             'stream_options','n','user','tools','tool_choice','parallel_tool_calls','frequency_penalty','presence_penalty',
             'response_format','logprobs','top_logprobs','chat_template_kwargs','preserve_thinking'}
    unknown=data.keys()-allowed
    if unknown:
        raise APIError(400, 'Unsupported parameters: '+', '.join(sorted(unknown)))
    # Qwen clients (including OMP) may request preservation of earlier thinking.
    # This text-only worker always uses reasoning-off and carries no thinking traces.
    template=data.get('chat_template_kwargs')
    if template is None: template={}
    if (not isinstance(template,dict) or template.keys()-{'preserve_thinking','enable_thinking','thinking'}
            or any(type(value) is not bool for value in template.values())
            or template.get('enable_thinking',False) or template.get('thinking',False)
            or ('preserve_thinking' in data and type(data['preserve_thinking']) is not bool)):
        raise APIError(400,'Qraft text API supports only reasoning-off chat template options','unsupported_feature')
    if data.get('model') != model:
        raise APIError(404,'Model not found','model_not_found')
    if type(data.get('n',1)) is not int or data.get('n',1) != 1 or data.get('tools') or data.get('tool_choice') not in (None,'none') or data.get('parallel_tool_calls') or data.get('logprobs') or data.get('top_logprobs') or data.get('frequency_penalty',0)!=0 or data.get('presence_penalty',0)!=0 or data.get('response_format') not in (None,{'type':'text'}):
        raise APIError(400,'Only single-choice text completions are supported; tools and advanced sampling options are not implemented','unsupported_feature')
    messages=data.get('messages')
    if not isinstance(messages,list) or not 1<=len(messages)<=1024:
        raise APIError(400,'messages must be a nonempty array (up to 1024)')
    clean=[]
    for m in messages:
        if not isinstance(m,dict) or m.get('role') not in ('system','developer','user','assistant') or m.get('tool_calls') or m.get('function_call'):
            raise APIError(400,'Unsupported message role or tool calls')
        content=m.get('content')
        if isinstance(content,list):
            if any(not isinstance(p,dict) or p.get('type')!='text' or not isinstance(p.get('text'),str) for p in content):
                raise APIError(400,'Only text content parts are supported')
            content=''.join(p['text'] for p in content)
        if not isinstance(content,str):
            raise APIError(400,'Message content must be text')
        try: content.encode('utf-8')
        except UnicodeEncodeError: raise APIError(400,'Invalid Unicode in message') from None
        clean.append((m['role'],content))
    if 'max_tokens' in data and 'max_completion_tokens' in data and data['max_tokens']!=data['max_completion_tokens']:
        raise APIError(400,'Conflicting token limits')
    limit=_number(data.get('max_completion_tokens',data.get('max_tokens',256)),1,200000,'max_tokens',integer=True)
    temperature=_number(data.get('temperature',0),0,2,'temperature')
    top_p=_number(data.get('top_p',1),0,1,'top_p',exclusive_min=True)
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
    frame=f'{limit} {temperature} {top_p} {seed} {len(clean)} {len(stops)}\n'
    frame+=''.join(f'{role} {_hex(text)}\n' for role,text in clean)
    frame+=''.join(_hex(s)+'\n' for s in stops)
    return frame,stream,options.get('include_usage',False)


class Worker:
    """One process owns the loaded weights and all CUDA state."""
    def __init__(self, command):
        self.lock=threading.Lock()
        self.dead=False
        self.process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                      text=True,encoding='ascii',bufsize=1)
        try:
            if self._read()!='READY': raise RuntimeError('Native worker did not start')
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
            if code=='context_length_exceeded': raise APIError(400,message,code)
            self.close()
            raise APIError(503,message,'worker_error')

    def begin(self,frame):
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
        decoder=codecs.getincrementaldecoder('utf-8')('replace')
        while True:
            line=self._read(); self._check_error(line)
            try:
                if line.startswith('TOKEN '):
                    piece=decoder.decode(bytes.fromhex(line[6:]))
                    if piece: yield 'text',piece
                    continue
                tag,reason,count=line.split()
                if tag!='END' or reason not in ('stop','length') or int(count)<0: raise ValueError()
                tail=decoder.decode(b'',final=True)
                if tail: yield 'text',tail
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
            return json.loads(raw.decode('utf-8'),parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
        except (ValueError,UnicodeError,TimeoutError): raise APIError(400,'Invalid JSON body') from None

    def do_POST(self):
        worker=self.server.worker
        acquired=False
        stream_started=False
        events=None
        try:
            self._guard()
            if self.path!='/v1/chat/completions': raise APIError(404,'Unknown endpoint','not_found')
            frame,stream,include_usage=validate(self._read_request(),self.server.model)
            acquired=worker.lock.acquire(blocking=False)
            if not acquired: raise APIError(429,'Qraft is busy with another request','engine_busy')
            prompt=worker.begin(frame)
            events=worker.events()
            base={'id':'chatcmpl-'+secrets.token_hex(12),'created':int(time.time()),'model':self.server.model}
            if stream:
                self.send_response(200)
                self.send_header('Content-Type','text/event-stream; charset=utf-8')
                self.send_header('Cache-Control','no-cache')
                self.send_header('Connection','close')
                self.end_headers(); self.close_connection=True; stream_started=True
                def send(delta,finish=None):
                    self._event({**base,'object':'chat.completion.chunk','choices':[{'index':0,'delta':delta,'finish_reason':finish}],**({'usage':None} if include_usage else {})})
                send({'role':'assistant','content':''})
                for event,value in events:
                    if event=='text': send({'content':value})
                    else:
                        reason,count=value; send({},reason)
                        if include_usage: self._event({**base,'object':'chat.completion.chunk','choices':[],'usage':usage(prompt,count)})
                self._event('[DONE]')
            else:
                text=[]
                for event,value in events:
                    if event=='text': text.append(value)
                    else: reason,count=value
                self._json(200,{**base,'object':'chat.completion','choices':[{'index':0,'message':{'role':'assistant','content':''.join(text)},'finish_reason':reason}], 'usage':usage(prompt,count)})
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
