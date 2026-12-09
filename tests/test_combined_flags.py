import asyncio

from cloudpac.client import StreamClient
from cloudpac.server import StreamServer
from cloudpac.sources.stub_pacman import StubPacman


def test_block_previews_and_the_pacman_predictor_work_together():
    async def scenario():
        server = StreamServer(StubPacman, host="127.0.0.1", port=0, fps=30, speculative_branches=5,
                              preview_delta=True, predictor="pacman", preview_order="probability")
        await server.start()
        client = StreamClient("127.0.0.1", server.port)
        params = await client.connect()
        task = asyncio.create_task(client.run())
        await asyncio.sleep(0.4)
        client.send_buttons([2])
        await asyncio.sleep(0.8)
        previews = client.stats.previews_received
        await client.close()
        task.cancel()
        await server.stop()
        return params, previews

    params, previews = asyncio.run(scenario())
    assert params["preview_delta_v1"] is True and params["predictor"] == "pacman"
    assert previews > 0
