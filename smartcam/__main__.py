"""Run smartcam: go2rtc, recorders, live detection and the web UI.  Usage: uv run python -m smartcam"""

import asyncio
import logging
import os
import signal
import sys

import uvicorn

from . import detection, go2rtc, recorder, retention, timesync
from .config import load_config
from .db import Database
from .alarm import Alarm, AlarmConfig
from .events import EventEngine, RulesConfig
from .faces import FacesConfig, Recognition
from .people import People
from .wallfeed import WallConfig, WallFeed
from .web import create_app


log = logging.getLogger("smartcam")

STOP_GRACE = 30.0   # seconds a crashed smartcam gets to shut down cleanly before it just exits


class Restart(Exception):
    """Raised to leave the task group cleanly and start again with the new config."""


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config()
    db = Database(cfg.paths.data / "smartcam.db")
    engine = EventEngine(cfg, db, RulesConfig(**cfg.rules))
    people = People(db)
    if FacesConfig(**cfg.faces).enabled:
        Recognition(cfg, engine, people)   # loads the face models; sets engine.recognizer
    alarm = None
    if AlarmConfig(**cfg.alarm).enabled:
        alarm = Alarm(cfg, db, engine)
    if cfg.mqtt.enabled:
        from .ha.mqtt import HaMqtt
        mqtt = HaMqtt(cfg, engine, alarm)
    link = smoke = escalation = None
    if cfg.ha.enabled:
        from .ha.link import HaLink
        from .ha.notify import HaNotifier
        from .smoke import Smoke, SmokeConfig
        HaNotifier(cfg, engine, alarm)
        smoke = Smoke(cfg, db, alarm, mqtt if cfg.mqtt.enabled else None) \
            if alarm is not None and SmokeConfig(**cfg.smoke).entities else None
        from .escalation import Escalation, EscalationConfig
        if alarm is not None and EscalationConfig(**cfg.escalation).enabled:
            escalation = Escalation(cfg, alarm)   # a confirmed alarm: lights to full, siren on the speakers
        link = HaLink(cfg, engine, alarm, smoke, people)   # alarm/away entities, push buttons, smoke sensors, people
    person_lights = None
    if cfg.ha.enabled and any(c.person_lights for c in cfg.cameras.values()):
        from .ha.person_lights import PersonLights, PersonLightsConfig
        if PersonLightsConfig(**cfg.person_lights).enabled:
            person_lights = PersonLights(cfg, engine, db=db)
    doorbell = None
    if cfg.ha.enabled and cfg.doorbell.get("entity"):
        from .ha.doorbell import Doorbell
        doorbell = Doorbell(cfg, db, mqtt if cfg.mqtt.enabled else None)
    presence = None
    from .presence import PresenceConfig, PresenceSimulator
    pc = PresenceConfig(**cfg.presence)
    if cfg.ha.enabled and alarm is not None and (pc.enabled or pc.lights):   # lights alone: learn and preview only
        presence = PresenceSimulator(cfg, db, alarm)
        if cfg.mqtt.enabled:
            mqtt.attach_presence(presence)
    watchdog = None
    from .power import PowerWatchdog
    if (wd := PowerWatchdog(cfg)).last_frame:   # any camera it can restart
        watchdog = wd
    restart = asyncio.Event()
    server = uvicorn.Server(uvicorn.Config(create_app(cfg, db, engine, restart, alarm, presence, doorbell, smoke, people, escalation), host="0.0.0.0", port=cfg.web.port,
                                           log_level="warning", lifespan="off"))  # no startup hooks
    if alarm is not None:
        await alarm.startup()
    try:
        stopping: list[asyncio.TimerHandle] = []

        def on_crash() -> None:
            server.should_exit = True   # else the web UI keeps answering and the healthcheck stays green
            if not stopping:            # and if something won't stop, leave anyway so Docker starts us again
                stopping.append(asyncio.get_running_loop().call_later(STOP_GRACE, _exit_now))

        async with asyncio.TaskGroup() as tg:
            def start(name: str, coro) -> None:
                tg.create_task(_watched(name, coro, on_crash), name=name)

            start("go2rtc", go2rtc.run(cfg))
            await asyncio.sleep(2)  # let go2rtc open its RTSP port before anything connects
            start("recorders", recorder.run(cfg, should_record=lambda name: engine.away))
            start("retention", retention.run(cfg, db))
            start("timesync", timesync.run(cfg))
            start("detection", detection.run(cfg, engine, watchdog))
            if watchdog is not None:
                start("stream watchdog", watchdog.run())
            start("web server", server.serve())
            if cfg.mqtt.enabled:
                start("MQTT", mqtt.run())
            if link is not None:
                start("Home Assistant link", link.run())
            if presence is not None:
                start("presence", presence.run())
            if alarm is not None:
                start("alarm clock", alarm.morning_clock())
            if doorbell is not None:
                start("doorbell", doorbell.run())
            if person_lights is not None:
                start("person lights", person_lights.resume())   # lights left up by a crash or restart go back
            if WallConfig(**cfg.wall).enabled:
                start("wall feed", WallFeed(cfg, engine).run())
            start("restart", _restart_on(restart))
    finally:
        if alarm is not None:
            await alarm.close()   # an alarm in progress switches its warning lights off


async def _watched(name: str, coro, on_crash) -> None:
    """Run one of smartcam's tasks. If it fails, say so: a task group cancels the other tasks without a
    word, and a half-stopped smartcam (web UI up; no go2rtc, recorders or Home Assistant) looks healthy."""
    try:
        await coro
    except Restart:
        raise
    except Exception:
        log.exception("%s failed; stopping smartcam so it starts again", name)
        on_crash()
        raise


def _exit_now() -> None:
    log.critical("smartcam did not stop within %.0fs of a failure; exiting", STOP_GRACE)
    logging.shutdown()
    os._exit(1)


async def _restart_on(event: asyncio.Event) -> None:
    await event.wait()
    await asyncio.sleep(0.5)   # let the HTTP response go out
    log.info("restarting to apply the new config")
    raise Restart


async def run_until_stopped() -> bool:
    """Run until stopped. Returns True if a restart was requested (to apply a new config)."""
    # `docker stop` sends SIGTERM: cancel cleanly so lights are switched back and recorders stop.
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)
    restart = False
    try:
        await main()
    except* Restart:
        restart = True
    return restart


if __name__ == "__main__":
    restart = False
    try:
        restart = asyncio.run(run_until_stopped())
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    if restart:
        # Everything has shut down (lights back, recorders stopped); start over in this process.
        os.execv(sys.executable, [sys.executable, "-m", "smartcam"])
