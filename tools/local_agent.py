"""Two requests, one harmless local function, no retries. Uses only loopback."""
import argparse
import http.client
import json
import os
import re
import secrets

MODEL = 'qwen4-35b-a3b'
TOOL = {
    'type': 'function',
    'function': {
        'name': 'inspect',
        'description': 'Return a synthetic receipt for the supplied label.',
        'strict': True,
        'parameters': {
            'type': 'object',
            'properties': {'value': {'type': 'string'}},
            'required': ['value'],
            'additionalProperties': False,
        },
    },
}


def post(port, key, request):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=60)
    headers = {'Content-Type': 'application/json'}
    if key:
        headers['Authorization'] = 'Bearer ' + key
    try:
        conn.request('POST', '/v1/chat/completions', json.dumps(request), headers)
        response = conn.getresponse()
        return response.status, json.loads(response.read())
    finally:
        conn.close()


def check(ok, detail):
    if not ok:
        raise RuntimeError(detail)


def one_choice(reply, finish):
    status, body = reply
    if status != 200:
        raise RuntimeError(f'HTTP {status} {body["error"]["code"]}')
    choice, = body['choices']
    check(choice['finish_reason'] == finish, 'Unexpected finish reason or token limit')
    message = choice['message']
    check(message['role'] == 'assistant', 'Expected assistant')
    return message


def first_request():
    user = 'Use inspect with value pine. After the tool returns, reply with only the receipt code.'
    return dict(model=MODEL, messages=[dict(role='user', content=user)], tools=[TOOL],
                tool_choice={'type': 'function', 'function': {'name': 'inspect'}},
                parallel_tool_calls=False, reasoning_effort='off', temperature=0, seed=16, max_tokens=32)


def inspect(value):
    # Pure synthetic result. No file, network, subprocess or external tool access.
    check(value == 'pine', 'Unexpected label')
    return {'receipt': 'PINE-' + str(1000 + secrets.randbelow(9000))}


def exchange(send):
    request = first_request()
    assistant = one_choice(send(request), 'tool_calls')
    check(assistant.get('content') is None and not assistant.get('reasoning_content'),
          'Mixed call and text')
    call, = assistant['tool_calls']
    check(call['type'] == 'function' and re.fullmatch(r'[A-Za-z0-9_-]{1,128}', call['id']),
          'Invalid call type or ID')
    fn = call['function']
    check(fn['name'] == 'inspect', 'Unexpected function')
    # Keep duplicate keys visible. Only the exact allowed argument may reach the function.
    pairs = json.loads(fn['arguments'], object_pairs_hook=list)
    check(pairs == [('value', 'pine')], 'Unexpected arguments')
    result = inspect(pairs[0][1])
    tool = dict(role='tool', tool_call_id=call['id'], content=json.dumps(result))
    follow = dict(request, messages=request['messages'] + [assistant, tool], tool_choice='none')
    answer = one_choice(send(follow), 'stop')
    check('tool_calls' not in answer and not answer.get('reasoning_content') and
          answer['content'].strip() == result['receipt'], 'Unexpected final answer or repeated call')
    return fn, result, answer['content']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8080)
    args = parser.parse_args()
    function, result, answer = exchange(lambda data: post(args.port, os.getenv('QRAFT_API_KEY'), data))
    print(json.dumps(dict(call=function, client_result=result, final=answer), indent=2))
