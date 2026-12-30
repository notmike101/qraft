import http.client
import json
from pathlib import Path
import sys
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import openai_server as api

class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.worker = api.Worker([sys.executable, '-u', str(ROOT / 'tests/fake_api_worker.py')])
        cls.server = api.create_server('127.0.0.1', 0, 'qraft', 'secret', cls.worker)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.port = cls.server.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.worker.close()
        cls.thread.join()

    def request(self, url, payload=None, key='secret'):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=4)
        headers = {} if key is None else {'Authorization': f'Bearer {key}'}
        c.request('GET' if payload is None else 'POST', url, None if payload is None else json.dumps(payload),
                  headers={**headers, 'Content-Type': 'application/json'})
        r = c.getresponse()
        result = r.status, r.getheader('Content-Type'), r.read().decode()
        c.close()
        return result

    def chat(self, text='hello', **extra):
        return {'model': 'qraft', 'messages': [{'role': 'user', 'content': text}], 'max_tokens': 8, **extra}

    def test_models_and_auth(self):
        self.assertEqual(self.request('/v1/models',key=None)[0],401)
        self.assertEqual(self.request('/v1/models',key='wrong')[0],401)
        status, _, raw = self.request('/v1/models')
        self.assertEqual(status,200)
        self.assertEqual(json.loads(raw)['data'][0]['id'],'qraft')

    def test_json_and_worker_reuse(self):
        for prompt in ('hello', 'again'):
            status, _, raw = self.request('/v1/chat/completions', self.chat(prompt))
            self.assertEqual(status,200)
            d=json.loads(raw)
            self.assertEqual(d['choices'][0]['message']['content'], '€'+prompt)
            self.assertEqual(d['choices'][0]['finish_reason'],'stop')
            self.assertEqual(d['usage'],{'prompt_tokens':7,'completion_tokens':3,'total_tokens':10})

    def test_streaming_utf8_and_usage(self):
        status, mime, raw = self.request('/v1/chat/completions',self.chat(stream=True,stream_options={'include_usage':True}))
        self.assertEqual(status,200)
        self.assertIn('text/event-stream',mime)
        rows=[x[6:] for x in raw.splitlines() if x.startswith('data: ')]
        self.assertEqual(rows[-1],'[DONE]')
        chunks=[json.loads(x) for x in rows[:-1]]
        self.assertEqual(chunks[0]['choices'][0]['delta']['role'],'assistant')
        self.assertEqual(''.join(c['choices'][0]['delta'].get('content','') for c in chunks if c['choices']),'€hello')
        self.assertEqual(chunks[-2]['choices'][0]['finish_reason'],'stop')
        self.assertEqual(chunks[-1]['usage']['total_tokens'],10)

    def test_immediate_eos_usage(self):
        status,_,raw=self.request('/v1/chat/completions',self.chat('immediate_eos'))
        self.assertEqual(status,200)
        d=json.loads(raw)
        self.assertEqual(d['choices'][0]['message']['content'],'')
        self.assertEqual(d['choices'][0]['finish_reason'],'stop')
        self.assertEqual(d['usage'],{'prompt_tokens':7,'completion_tokens':1,'total_tokens':8})
        status,_,raw=self.request('/v1/chat/completions',self.chat('immediate_eos',stream=True,stream_options={'include_usage':True}))
        self.assertEqual(status,200)
        rows=[json.loads(x[6:]) for x in raw.splitlines() if x.startswith('data: {')]
        self.assertEqual(rows[-2]['choices'][0]['finish_reason'],'stop')
        self.assertTrue(all(not c['choices'] or not c['choices'][0]['delta'].get('content') for c in rows))
        self.assertEqual(rows[-1]['usage'],{'prompt_tokens':7,'completion_tokens':1,'total_tokens':8})

    def test_bad_requests(self):
        for payload in (self.chat(model='wrong'),self.chat(max_tokens=-1),self.chat(messages=[{'role':'tool','content':'x'}]),
                        self.chat(n=2),self.chat(n=True),self.chat(temperature=3),self.chat(max_tokens=10**1000),self.chat(stream_options=[]),self.chat(tools=[{'type':'function'}]),self.chat('too_long')):
            status,_,raw=self.request('/v1/chat/completions',payload)
            self.assertIn(status,(400,404))
            self.assertIn('error',json.loads(raw))
        self.assertEqual(self.request('/v1/chat/completions',self.chat(),key=None)[0],401)

    def test_busy_does_not_corrupt_worker(self):
        self.assertTrue(self.worker.lock.acquire(blocking=False))
        try:
            self.assertEqual(self.request('/v1/chat/completions', self.chat())[0],429)
        finally:
            self.worker.lock.release()
        self.assertEqual(self.request('/v1/chat/completions', self.chat())[0],200)

    def test_omp_reasoning_off_metadata(self):
        status,_,raw=self.request('/v1/chat/completions',self.chat(chat_template_kwargs={'preserve_thinking':True},preserve_thinking=True,stream=True))
        self.assertEqual(status,200)
        self.assertIn('[DONE]',raw)
        self.assertEqual(self.request('/v1/chat/completions',self.chat(chat_template_kwargs={'enable_thinking':True}))[0],200)

    def test_model_sampling_presets_and_overrides(self):
        for effort, expected in [('high', ['1.0','0.95','20','0.0','0.0','1.0']),
                                 ('low', ['1.0','0.95','20','0.0','0.0','1.0']),
                                 ('xhigh', ['1.0','0.95','20','0.0','0.0','1.0']),
                                 ('off', ['0.7','0.8','20','0.0','1.5','1.0'])]:
            frame, _, _ = api.validate(self.chat(reasoning_effort=effort,seed=42),'qraft')
            parts = frame.splitlines()[0].split()
            self.assertEqual(parts[1:7],expected)
            self.assertEqual(parts[7:9],[effort,'1'])
        a,_,_=api.validate(self.chat(),'qraft')
        self.assertEqual(a.splitlines()[0].split()[1:9],['1.0','0.95','20','0.0','0.0','1.0','high','1'])
        b,_,_=api.validate(self.chat(chat_template_kwargs={'enable_thinking':False,'preserve_thinking':False},
                                     temperature=0,top_p=1,top_k=0,min_p=.1,presence_penalty=-.5,repetition_penalty=1.1),'qraft')
        self.assertEqual(b.splitlines()[0].split()[1:9],['0','1','0','0.1','-0.5','1.1','off','0'])
        nested,_,_=api.validate(self.chat(chat_template_kwargs={'reasoning_effort':'low'},top_k=-1),'qraft')
        self.assertEqual(nested.splitlines()[0].split()[3],'0')
        self.assertEqual(nested.splitlines()[0].split()[7],'low')

    def test_effort_conflicts_and_invalid_sampling(self):
        for data in [dict(reasoning_effort='medium'),dict(reasoning_effort='off',enable_thinking=True),
                     dict(reasoning_effort='low',chat_template_kwargs={'enable_thinking':False}),
                     dict(top_k=True),dict(min_p=float('nan')),dict(repetition_penalty=0)]:
            with self.assertRaises(api.APIError): api.validate(self.chat(**data),'qraft')

    def test_reasoning_content_separated_and_history(self):
        messages=[{'role':'user','content':'hi'}, {'role':'assistant','content':'answer','reasoning_content':'prior'},
                  {'role':'user','content':'reason_fixture'}]
        frame,_,_=api.validate(self.chat(messages=messages,reasoning_effort='high'),'qraft')
        self.assertEqual(frame.splitlines()[2].split(),['assistant','616e73776572','7072696f72'])
        status,_,raw=self.request('/v1/chat/completions',self.chat('reason_fixture'))
        self.assertEqual(status,200)
        message=json.loads(raw)['choices'][0]['message']
        self.assertEqual(message['reasoning_content'],'plan \u20ac')
        self.assertEqual(message['content'],'answer')
        status,_,raw=self.request('/v1/chat/completions',self.chat('reason_fixture',stream=True,stream_options={'include_usage':True}))
        self.assertEqual(status,200)
        rows=[json.loads(x[6:]) for x in raw.splitlines() if x.startswith('data: {')]
        self.assertEqual(''.join(x['choices'][0]['delta'].get('reasoning_content','') for x in rows if x['choices']),'plan \u20ac')
        self.assertEqual(''.join(x['choices'][0]['delta'].get('content','') for x in rows if x['choices']),'answer')
        self.assertEqual(rows[-1]['usage']['completion_tokens'],5)

    def test_old_native_worker_protocol_is_rejected(self):
        old=None
        try:
            with self.assertRaises(RuntimeError):
                old=api.Worker([sys.executable,'-u','-c','print("READY",flush=True)'])
        finally:
            if old is not None: old.close()

    def test_optional_key(self):
        server=api.create_server('127.0.0.1',0,'qraft',None,self.worker)
        t=threading.Thread(target=server.serve_forever,daemon=True); t.start()
        old=self.port; self.port=server.server_address[1]
        try: self.assertEqual(self.request('/v1/models',key=None)[0],200)
        finally: self.port=old; server.shutdown(); server.server_close(); t.join()

if __name__ == '__main__': unittest.main()
