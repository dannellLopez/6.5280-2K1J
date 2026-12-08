import asyncio
import json

import pytest

from cloudpac.client import StreamClient
from cloudpac.codec import encode_frame
from cloudpac.evaluation import Evaluation, read_events, summarize
from cloudpac.protocol import FrameHeader
from cloudpac.server import StreamServer
from cloudpac.sources.stub_pacman import StubPacman


def test_summary_separates_superseded_decode_and_presentation():
    events = [
        {'event': 'session', 't': 0, 'metadata': {'mode': 'gui'}},
        {'event': 'input', 't': .01, 'seq': 1},
        {'event': 'input', 't': .02, 'seq': 2},
        {'event': 'input_status', 't': .03, 'seq': 1, 'status': 'superseded'},
        {'event': 'input_status', 't': .03, 'seq': 2, 'status': 'applied'},
        {'event': 'received', 't': .05, 'bytes': 100},
        {'event': 'decoded', 't': .06, 'input_seq': 2, 'decode_ms': 10},
        {'event': 'presented', 't': .08, 'input_seq': 2},
        {'event': 'presented', 't': .12, 'input_seq': 2},
        {'event': 'input', 't': .15, 'seq': 3},
        {'event': 'input_status', 't': .16, 'seq': 3, 'status': 'applied'},
        {'event': 'input', 't': .17, 'seq': 4},
        {'event': 'end', 't': .5},
    ]
    result = summarize(events)
    assert result['inputs'] == 4
    assert result['inputs_superseded_before_step'] == 1
    assert result['inputs_applied_without_presentation'] == 1
    assert result['inputs_unconfirmed'] == 1
    assert result['input_to_decode_ms']['p50'] == pytest.approx(40)
    assert result['input_to_presentation_ms']['p50'] == pytest.approx(60)
    assert result['input_to_presentation_ms']['count'] == 1
    assert result['stall_count'] == 1  # frozen final frame is included
    assert result['stall_excess_ms'] == pytest.approx(280)


def test_headless_is_not_display_latency_and_files_are_not_overwritten(tmp_path):
    path = tmp_path / 'run.jsonl'
    evaluation = Evaluation(path, {'mode': 'headless'})
    evaluation.emit('input', seq=1, buttons=[1])
    evaluation.emit('decoded', tick=1, input_seq=1, decode_ms=.1)
    evaluation.close()
    evaluation.close()
    result = json.loads(path.with_suffix('.summary.json').read_text())
    assert result['input_to_decode_ms']['count'] == 1
    assert result['input_to_presentation_ms'] is None
    assert result['stall_count'] is None
    with pytest.raises(FileExistsError):
        Evaluation(path, {'mode': 'headless'})


def test_exact_input_only_and_present_once(tmp_path):
    client = StreamClient('unused')
    client.evaluation = Evaluation(tmp_path / 'gui.jsonl', {'mode': 'gui'})
    client.evaluation.emit('input', seq=1, buttons=[1])
    client.evaluation.emit('input', seq=2, buttons=[2])
    header = FrameHeader(tick=4, base_tick=4, input_seq=2, server_ts=0, deadline_ms=100)
    client._on_frame(header, encode_frame(StubPacman().render(), 80), 100)
    client.evaluation.present(header)
    client.evaluation.present(header)
    client.evaluation.close()
    result = summarize(read_events(tmp_path / 'gui.jsonl'))
    assert result['inputs_decoded'] == result['inputs_presented'] == 1
    assert result['presented_frames'] == 1
    assert result['inputs_unconfirmed'] == 1


def test_loopback_evaluation_tracks_supersession(tmp_path):
    async def scenario():
        server = StreamServer(StubPacman, host='127.0.0.1', port=0, fps=60)
        await server.start()
        client = StreamClient('127.0.0.1', server.port, evaluation=tmp_path / 'run.jsonl')
        task = None
        try:
            await client.connect()
            task = asyncio.create_task(client.run())
            # Two writes before yielding: latest-state semantics supersede the first.
            client.send_buttons([0])
            client.send_buttons([2])
            await asyncio.sleep(.3)
        finally:
            await client.close()
            if task:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            await server.stop()
        return summarize(read_events(tmp_path / 'run.jsonl'))
    result = asyncio.run(scenario())
    assert result['inputs'] == 2
    assert result['inputs_superseded_before_step'] == 1
    assert result['inputs_decoded'] == 1
    assert result['input_to_presentation_ms'] is None
    assert result['complete']
