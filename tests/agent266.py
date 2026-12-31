"""Short real Q4 worker smoke. Default is in memory. --loopback binds only 127.0.0.1."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import secrets
import subprocess
import threading
from time import perf_counter
from unittest.mock import patch

from test_tool_calls import api, post
import local_agent as client


def free_mib():
    return int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free',
                                        '--format=csv,noheader,nounits'], text=True).strip())


def smoke(worker, send, out, digest, transport):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['transport','worker_sha256','case','http','finish','prompt_tokens',
                     'completion_tokens','seconds','free_MiB','client_calls','public_result'])
    cases = iter(('named', 'result'))
    with patch.object(client, 'inspect', wraps=client.inspect) as executed:
        def record(case, data):
            start = perf_counter()
            status, body = send(data)
            elapsed = perf_counter() - start
            public = ''
            if status == 200:
                choice, = body['choices']
                msg = choice['message']
                finish = choice['finish_reason']
                if finish == 'tool_calls':
                    public = msg['tool_calls'][0]['function']['arguments']
                elif case in ('result', 'plain'):
                    public = msg['content']
            else:
                finish = body['error']['code']
                assert 'choices' not in body
            usage = body.get('usage', {})
            free = free_mib()
            writer.writerow([transport,digest,case,status,finish,usage.get('prompt_tokens',''),
                             usage.get('completion_tokens',''),round(elapsed,6),free,executed.call_count,public])
            out.flush()
            print(case, status, finish, free, repr(public), flush=True)
            assert free >= 640
            return status, body

        _, result, final = client.exchange(lambda req: record(next(cases), req))
        assert final.strip() == result['receipt']
        first = client.first_request()
        assert record('short', dict(first, max_tokens=1))[1]['error']['code'] == 'truncated_tool_call'
        assert record('auto', dict(first, tool_choice='auto'))[1]['error']['code'] == 'unsupported_feature'
        bad = dict(first, tools=[{'type':'function','function':{'name':'inspect','parameters':{'type':'array'}}}])
        assert record('schema', bad)[1]['error']['code'] == 'unsupported_tool_schema'
        assert record('orphan', dict(first, tool_choice='none', messages=[
            {'role':'tool','tool_call_id':'wrong','content':'error'}]))[1]['error']['code'] == 'invalid_tool_history'
        plain = dict(model=client.MODEL, temperature=0, seed=16, reasoning_effort='off', max_tokens=24,
                     messages=[dict(role='user',content='Reply only with the word violet.')])
        answer = client.one_choice(record('plain', plain), 'stop')
        assert answer['content'].strip().lower() == 'violet' and 'tool_calls' not in answer
        assert 'reasoning_content' not in answer
        status, body = record('reasoning', dict(plain, reasoning_effort='high', max_tokens=64))
        msg = body['choices'][0]['message']
        assert status == 200 and 'tool_calls' not in msg
        assert msg.get('reasoning_content') and msg['reasoning_content'] not in msg['content']
        executed.assert_called_once_with('pine')
        assert worker.process.poll() is None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker', type=Path, default=Path('build/api266/qraft_worker.exe'))
    p.add_argument('--loopback', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if not __debug__ or free_mib() < 23000:
        raise SystemExit('Use an idle RTX 3090 and enable assertions')
    digest = sha256(args.worker.read_bytes()).hexdigest()
    with args.output.open('x', newline='', encoding='utf-8') as out:
        worker = api.Worker([str(args.worker.resolve()), '--ctx', '1024', '--chunk', '64'])
        try:
            assert worker.history
            if not args.loopback:
                smoke(worker, lambda data: post(worker, data), out, digest, 'memory')
                return
            key = secrets.token_hex(24)
            with api.create_server('127.0.0.1', 0, api.MODEL, key, worker) as server:
                port = server.server_address[1]
                print('Loopback port', port, flush=True)
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    assert client.post(port, None, client.first_request())[0] == 401
                    smoke(worker, lambda data: client.post(port, key, data), out, digest, 'loopback')
                finally:
                    server.shutdown()
                    thread.join()
        finally:
            worker.close()


if __name__ == '__main__':
    main()
