"""One authenticated synthetic Q4 exchange. Never connect to an existing server."""
import argparse
from hashlib import sha256
import http.client
import json
import os
from pathlib import Path
import secrets
import socket
import threading
from unittest.mock import patch

from agent266 import api, client, free_mib


def run(path, evidence):
    evidence.update(worker_sha256=sha256(path.read_bytes()).hexdigest(),
                    context=1024, chunk=64, client_pid=os.getpid(), turns=[])
    key = secrets.token_hex(32)
    worker = api.Worker([str(path.resolve()), '--ctx', '1024', '--chunk', '64'])
    try:
        evidence['worker_pid'] = worker.process.pid
        assert worker.history
        with api.create_server('127.0.0.1', 0, api.MODEL, key, worker) as server:
            host, port = server.socket.getsockname()
            evidence.update(host=host, port=port)
            assert host == '127.0.0.1'
            thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
            thread.start()
            try:
                # Check the auth guard without submitting another generation.
                conn = http.client.HTTPConnection(host, port, timeout=5)
                try:
                    conn.request('GET', '/v1/models')
                    response = conn.getresponse()
                    evidence['unauthenticated_get'] = response.status
                    assert response.status == 401 and json.loads(response.read())['error']['code'] == 'invalid_api_key'
                finally:
                    conn.close()

                def send(request):
                    assert len(evidence['turns']) < 2
                    status, body = client.post(port, key, request)
                    row = dict(http=status, choice=request['tool_choice'])
                    evidence['turns'].append(row)
                    if status == 200:
                        choice, = body['choices']
                        row.update(finish=choice['finish_reason'], usage=body['usage'])
                        if len(evidence['turns']) == 1:
                            call, = choice['message']['tool_calls']
                            row.update(call_id=call['id'], function=call['function'])
                        else:
                            tool = request['messages'][-1]
                            row.update(result_id=tool['tool_call_id'], result=json.loads(tool['content']),
                                       answer=choice['message']['content'])
                            assert tool['role'] == 'tool' and row['result_id'] == evidence['turns'][0]['call_id']
                    else:
                        row['error'] = body['error']['code']
                    return status, body

                with patch.object(client, 'inspect', wraps=client.inspect) as inspect:
                    client.exchange(send)
                    evidence['executions'] = inspect.call_count
                    inspect.assert_called_once_with('pine')
            finally:
                server.shutdown()
                thread.join()
    finally:
        worker.close()
        evidence['worker_exited'] = worker.process.poll() is not None
    with socket.socket() as probe:
        probe.settimeout(2)
        evidence['port_closed'] = probe.connect_ex((host, port)) in (10061, 111)
    evidence['listener_stopped'] = not thread.is_alive() and server.socket.fileno() == -1
    assert evidence['worker_exited'] and evidence['port_closed'] and evidence['listener_stopped']


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker', type=Path, default=Path('build/api266/qraft_worker.exe'))
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if not __debug__ or free_mib() < 23000:
        raise SystemExit('Use an idle RTX 3090 and enable assertions')
    data = {'passed': False}
    with args.output.open('x', encoding='utf-8', newline='\n') as out:
        try:
            run(args.worker, data)
            data['passed'] = True
        finally:
            json.dump(data, out, indent=2)
            out.write('\n')
