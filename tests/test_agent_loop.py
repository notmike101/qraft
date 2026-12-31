"""Model-free handler and client regression tests. No sockets or GPU."""
from copy import deepcopy
import json
from unittest import TestCase, main, mock

from test_tool_calls import api, post, Stub
import local_agent as client


def replay():
    req = client.first_request()
    req['tool_choice'] = 'none'
    fn = dict(name='inspect', arguments='{"value":"pine"}')
    call = dict(type='function', id='call_A', function=fn)
    req['messages'] += [dict(role='assistant', content=None, tool_calls=[call]),
                        dict(role='tool', content='receipt', tool_call_id='call_A')]
    return req


class Tests(TestCase):
    def test_round_trip(self):
        worker = Stub([('text', '{"value":"pine"}'), ('end', ('tool_calls', 6))])
        def send(data):
            if worker.starts:
                worker.sequence = [('text', 'PINE-1234'), ('end', ('stop', 5))]
            return post(worker, data)
        with mock.patch.object(client, 'inspect', return_value={'receipt':'PINE-1234'}) as inspect:
            self.assertEqual(client.exchange(send)[2], 'PINE-1234')
            inspect.assert_called_once_with('pine')
        self.assertEqual(worker.starts, 2)
        header, _, call, tool = worker.frame.splitlines()
        self.assertNotIn(' TOOL ', header)
        self.assertEqual(call.split()[0], 'assistant_call')
        self.assertEqual(bytes.fromhex(call.split()[1]).decode(),
                         '\n<function=inspect>\n<parameter=value>\npine\n</parameter>\n</function>\n')
        self.assertEqual(tool.split()[0], 'tool')
        self.assertEqual(json.loads(bytes.fromhex(tool.split()[1])), {'receipt':'PINE-1234'})

    def test_invalid_pair_rejected_before_inference(self):
        worker = Stub([])
        for edit in (
            lambda m: m.pop(), lambda m: m.pop(1), lambda m: m.extend(deepcopy(m[1:])),
            lambda m: m.insert(2, m[0]), lambda m: m[2].update(tool_call_id='other'),
            lambda m: m[2].update(content=None), lambda m: m[1].update(content='extra'),
            lambda m: m[1].update(reasoning_content='hidden'), lambda m: m[1].update(tool_calls=[]),
            lambda m: m[1]['tool_calls'].append(m[1]['tool_calls'][0]),
            lambda m: m[1]['tool_calls'][0]['function'].update(name='other'),
            lambda m: m[1]['tool_calls'][0].update(id=None),
        ):
            req = replay()
            edit(req['messages'])
            self.assertEqual(post(worker, req)[0], 400)
        for args in ('{"value":42}', '{"value":"</parameter>"}', '{"value":"x","value":"x"}',
                     '{"unknown":"x"}', '{"value":"x"} extra', '{', '{}', None):
            req = replay()
            req['messages'][1]['tool_calls'][0]['function']['arguments'] = args
            self.assertEqual(post(worker, req)[0], 400)
        for options in (dict(tool_choice='required'), dict(tools=[]), dict(tool_choice='auto')):
            self.assertEqual(post(worker, dict(replay(), **options))[0], 400)
        self.assertEqual(worker.starts, 0)

    def test_history_stream_channels(self):
        worker = Stub([('reasoning','private'), ('text','answer'), ('end', ('stop', 6))])
        status, events = post(worker, dict(replay(), reasoning_effort='high', stream=True))
        self.assertEqual(status, 200)
        deltas = [event['choices'][0]['delta'] for event in events]
        self.assertEqual(deltas[1:3], [{'reasoning_content':'private'}, {'content':'answer'}])

    def test_no_execution_on_wrong_argument_or_truncation(self):
        for events in ([('text','{"value":"oak"}'), ('end', ('tool_calls',6))],
                       [('text','{"value":"pine"}'), ('end', ('length',6))]):
            worker = Stub(events)
            with mock.patch.object(client, 'inspect') as inspect, self.assertRaises(RuntimeError):
                client.exchange(lambda data: post(worker,data))
            inspect.assert_not_called()
            self.assertEqual(worker.starts,1)

    def test_client_rejects_repeat_without_third_request(self):
        worker = Stub([('text','{"value":"pine"}'), ('end', ('tool_calls',6))])
        reply = post(worker, client.first_request())
        send = mock.Mock(return_value=reply)
        with mock.patch.object(client, 'inspect', return_value={'receipt':'x'}) as inspect:
            with self.assertRaises(RuntimeError):
                client.exchange(send)
            inspect.assert_called_once_with('pine')
        self.assertEqual(send.call_count,2)

    def test_old_worker_rejects_history_before_pipe_write(self):
        worker = api.Worker.__new__(api.Worker)
        worker.history = False
        with self.assertRaises(api.APIError) as ex:
            worker.begin(api.validate(replay(), api.MODEL)[0])
        self.assertEqual(ex.exception.code, 'unsupported_feature')


if __name__ == '__main__':
    main()
