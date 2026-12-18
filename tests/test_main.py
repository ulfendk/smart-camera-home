import asyncio
import logging

import pytest

from smartcam.__main__ import Restart, _watched


class FakeServer:
    """Like uvicorn.Server: serves until should_exit is set."""

    def __init__(self):
        self.should_exit = False

    async def serve(self):
        while not self.should_exit:
            await asyncio.sleep(0.01)


async def _fail():
    await asyncio.sleep(0.01)
    raise ValueError("File is not a zip file")


def test_a_failing_task_is_logged_and_stops_everything(caplog):
    server, crashes = FakeServer(), []

    def on_crash():
        crashes.append(1)
        server.should_exit = True

    async def main():
        async with asyncio.TaskGroup() as tg:
            tg.create_task(_watched("web server", server.serve(), on_crash))
            tg.create_task(_watched("detection", _fail(), on_crash))

    with caplog.at_level(logging.ERROR, logger="smartcam"), pytest.raises(ExceptionGroup) as info:
        asyncio.run(asyncio.wait_for(main(), 5))   # it ends: the process can exit and Docker restart it
    assert info.group_contains(ValueError)
    assert crashes == [1]
    assert "detection failed" in caplog.text and "File is not a zip file" in caplog.text


def test_restart_is_not_a_crash(caplog):
    crashes = []

    async def restart():
        raise Restart

    with caplog.at_level(logging.ERROR, logger="smartcam"), pytest.raises(Restart):
        asyncio.run(_watched("restart", restart(), lambda: crashes.append(1)))
    assert crashes == [] and "failed" not in caplog.text
