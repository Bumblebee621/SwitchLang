"""Restricted Linux input service. The GUI receives operational metadata only."""

import argparse
import asyncio
import contextlib
import ctypes
import logging
import multiprocessing
import os
from pathlib import Path
import pwd
import queue
import signal
import socket
import struct
import time

from core.service_desktop import CONTEXT_MAX_AGE, ServiceDesktop
from core.service_protocol import (DEFAULT_SETTINGS, MAX_MESSAGE_BYTES, ProtocolError,
                                   decode_message, encode_message, validate_response,
                                   validate_update)

LOGGER = logging.getLogger('switchlang.service')
VALID_SESSION_TYPES = frozenset({'wayland', 'x11'})


def _validate_session_types(session_types, raw=None):
    types = tuple(dict.fromkeys(session_types))
    if not types or not set(types).issubset(VALID_SESSION_TYPES):
        detail = repr(raw) if raw is not None else repr(types)
        raise ValueError(f'Unsupported session types: {detail}')
    return types


def parse_session_types(raw):
    types = tuple(part.strip() for part in raw.split(',') if part.strip())
    return _validate_session_types(types, raw=raw)


def _disable_core_dumps():
    # Linux ignores RLIMIT_CORE for piped core handlers. Disable dumping in
    # both the service and the freshly exec'd worker before either processes input.
    libc = ctypes.CDLL(None, use_errno=True)
    pr_set_dumpable = 4
    if libc.prctl(pr_set_dumpable, 0, 0, 0, 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def _engine_process(updates, statuses):
    """Own input descriptors in a disposable process with no user filesystem access."""
    _disable_core_dumps()
    logging.basicConfig(level=logging.WARNING, format='%(name)s: %(levelname)s: %(message)s')
    # A stopped/killed process cannot retain grabs or race a replacement engine.
    from core import os_linux, osapi
    from core.blacklist import DEFAULT_BLACKLIST, BlacklistManager
    from core.engine import EvaluationEngine
    from core.hooks import HookManager
    from core.quadgram import load_models
    from core.sensitivity import SensitivityManager
    import threading

    desktop = ServiceDesktop()
    os_linux.desktop = desktop
    os_linux.CHECK_CONTEXT_ON_KEY = True
    osapi.CHECK_CONTEXT_ON_KEY = True
    os_linux.get_foreground_exe = desktop.foreground_exe
    osapi.get_foreground_exe = desktop.foreground_exe
    data = Path(__file__).resolve().parent.parent / 'data'
    manager = None
    startup_complete = threading.Event()
    startup_failed = threading.Event()
    config = dict(DEFAULT_SETTINGS)

    def send_status(status):
        try:
            statuses.put_nowait(status)
        except queue.Full:
            pass

    try:
        initial = updates.get(timeout=CONTEXT_MAX_AGE)
        config.update(initial['settings'])
        desktop.update(initial['context'], initial.get('layout_ack'))
        models = load_models(str(data), load_so=True)
        engine = EvaluationEngine(models['en'], models['he'], str(data / 'collisions.json'),
                                  storage_dir=None, enable_logging=False,
                                  en_so_model=models.get('so'), model_mode=config['model_mode'])
        blacklist = BlacklistManager.__new__(BlacklistManager)
        blacklist.config_path = None
        blacklist.blacklisted = set(config['blacklist']) or set(DEFAULT_BLACKLIST)
        blacklist.tech_apps = set(config['tech_apps'])
        manager = HookManager(engine, SensitivityManager(config['baseline_delta'],
                                                       config['sensitivity_alpha']),
                              blacklist, config)

        def start_engine():
            try:
                manager.start()
            except Exception as exc:
                LOGGER.error('Input worker failed to start (%s)', type(exc).__name__)
                startup_failed.set()
            finally:
                startup_complete.set()

        starter = threading.Thread(target=start_engine, name='InputStartup', daemon=True)
        starter.start()
        while True:
            try:
                update = updates.get(timeout=0.05)
            except queue.Empty:
                update = None
            if update:
                desktop.update(update['context'], update.get('layout_ack'))
                if update['settings'] != config:
                    config = update['settings']
                    manager.apply_config(config)
                    blacklist.blacklisted = set(config['blacklist']) or set(DEFAULT_BLACKLIST)
                    blacklist.tech_apps = set(config['tech_apps'])
            if desktop.context() is None or startup_failed.is_set():
                break
            status = {'version': 1, 'enabled': manager.enabled,
                      'suspended': manager.is_suspended,
                      'active': startup_complete.is_set(),
                      'status': (('suspended' if manager.is_suspended else 'ready')
                                 if startup_complete.is_set() else 'starting')}
            request = desktop.pending_request()
            if request and status['active']:
                status['layout_request'] = request
            send_status(status)
    except Exception:
        # Exception values may contain input text. Emit a fixed diagnostic only.
        LOGGER.error('Input worker could not run')
    finally:
        desktop.disconnect()
        if manager:
            with contextlib.suppress(Exception):
                manager.stop()
        send_status({'version': 1, 'enabled': config['enabled'], 'suspended': False,
                     'active': False, 'status': 'input_unavailable'})


class EngineWorker:
    """Bounded metadata IPC and a killable input-process lifetime."""

    def __init__(self, process_context=None):
        self._context = process_context or multiprocessing.get_context('spawn')
        self.process = None
        self.updates = None
        self.statuses = None
        self.last_status = None

    @property
    def running(self):
        return self.process is not None and self.process.is_alive()

    def start(self, update):
        self.stop()
        self.updates = self._context.Queue(maxsize=8)
        self.statuses = self._context.Queue(maxsize=8)
        self.process = self._context.Process(target=_engine_process,
                                             args=(self.updates, self.statuses), daemon=True)
        self.updates.put_nowait(update)
        self.process.start()

    def update(self, update):
        if not self.running:
            raise RuntimeError('Input worker unavailable')
        self.updates.put_nowait(update)

    def status(self):
        if self.statuses:
            while True:
                try:
                    self.last_status = validate_response(self.statuses.get_nowait())
                except queue.Empty:
                    break
        return self.last_status

    def stop(self):
        if self.process:
            if self.process.is_alive() or getattr(self.process, 'pid', None) is not None:
                if self.process.is_alive():
                    self.process.terminate()
                self.process.join(timeout=0.5)
                if self.process.is_alive():
                    LOGGER.warning('Input worker did not exit on SIGTERM; sending SIGKILL')
                    self.process.kill()
                    self.process.join(timeout=0.5)
                    if self.process.is_alive():
                        LOGGER.error('Input worker still alive after SIGKILL')
            self.process.close()
            self.process = None
        for channel in (self.updates, self.statuses):
            if channel:
                channel.cancel_join_thread()
                channel.close()
        self.updates = self.statuses = None
        self.last_status = None


class Controller:
    """Control-plane state; input processing requires both session and context leases."""

    def __init__(self, worker=None, clock=time.monotonic):
        self.worker = worker or EngineWorker()
        self.clock = clock
        self.session_allowed = False
        self.connected = False
        self.context = None
        self.received = 0.0
        self.settings = dict(DEFAULT_SETTINGS)
        self.status_name = 'disconnected'
        self.retry_at = 0.0
        self.suspended_until = 0.0

    def set_session_allowed(self, allowed):
        self.session_allowed = bool(allowed)
        if not allowed:
            self.worker.stop()
            self.context = None
            self.status_name = 'inactive_session'

    def connect(self):
        self.disconnect()
        self.connected = True
        self.settings = dict(DEFAULT_SETTINGS)
        self.status_name = 'waiting_for_desktop'

    def disconnect(self):
        self.worker.stop()
        self.connected = False
        self.context = None
        self.settings = dict(DEFAULT_SETTINGS)
        self.status_name = 'disconnected'
        self.retry_at = 0.0
        self.suspended_until = 0.0

    def tick(self):
        if not self.session_allowed:
            self.worker.stop()
            self.context = None
            self.status_name = 'inactive_session'
        elif not self.connected or self.clock() - self.received > CONTEXT_MAX_AGE:
            self.worker.stop()
            self.context = None
            self.status_name = 'waiting_for_desktop' if self.connected else 'disconnected'

    def update(self, message):
        message = validate_update(message)
        self.settings.update(message.get('settings', {}))
        self.context = message['context']
        self.received = self.clock()
        if 'suspend' in message:
            self.suspended_until = (self.received + self.settings['suspend_duration_sec']
                                    if message['suspend'] else 0.0)
        self.tick()
        suspended = self.clock() < self.suspended_until
        if not self.settings['enabled']:
            self.worker.stop()
            self.status_name = 'disabled'
        elif suspended:
            self.worker.stop()
            self.status_name = 'suspended'
            self.retry_at = 0.0
        elif self.session_allowed and self.context:
            update = {'context': self.context, 'settings': dict(self.settings)}
            if 'layout_ack' in message:
                update['layout_ack'] = message['layout_ack']
            try:
                if not self.worker.running:
                    process = getattr(self.worker, 'process', None)
                    if process is not None:
                        LOGGER.warning('Input worker exited unexpectedly (exitcode=%s)', process.exitcode)
                        self.worker.stop()
                        self.status_name = 'input_unavailable'
                    if self.clock() >= self.retry_at:
                        self.worker.start(update)
                        self.retry_at = self.clock() + 2.0
                        self.status_name = 'starting'
                else:
                    self.worker.update(update)
            except (OSError, RuntimeError, queue.Full) as exc:
                LOGGER.warning('Input worker IPC failed (%s)', type(exc).__name__)
                self.worker.stop()
                self.status_name = 'input_unavailable'
        elif self.session_allowed:
            self.worker.stop()
            self.status_name = 'waiting_for_desktop'
        status = self.worker.status() if self.worker.running else None
        if status:
            request = status.get('layout_request')
            if request and self.clock() >= request['expires_at']:
                status = {key: value for key, value in status.items() if key != 'layout_request'}
            return status
        return {'version': 1, 'enabled': self.settings['enabled'], 'suspended': suspended,
                'active': False, 'status': self.status_name}


class SessionMonitor:
    """Independent logind authorization with fail-closed D-Bus and sleep handling."""

    def __init__(self, uid, seat, set_allowed, session_types=('wayland', 'x11')):
        self.uid = uid
        self.seat = seat
        self.set_allowed = set_allowed
        self.session_types = frozenset(_validate_session_types(session_types))
        self.bus = None
        self.sleeping = True
        self.session_path = None
        self.locked = False
        self.saw_locked_hint = False
        self.owner = None
        self.sleep_signal = None
        self.generation = 0

    def _signal(self, message):
        if (message.sender == 'org.freedesktop.DBus'
                and message.interface == 'org.freedesktop.DBus'
                and message.member == 'NameOwnerChanged'
                and message.body[0] == 'org.freedesktop.login1'):
            self.owner = None
            self.generation += 1
            self.set_allowed(False)
            self.bus.disconnect()
            return
        if not self.owner or message.sender != self.owner:
            return
        if (message.interface == 'org.freedesktop.DBus.Properties'
                and message.member == 'PropertiesChanged'
                and message.path in (self.session_path, '/org/freedesktop/login1')):
            changed = message.body[1]
            invalidated = message.body[2]
            sensitive = {'LockedHint', 'Active', 'State', 'PreparingForSleep'}
            if sensitive.intersection(changed) or sensitive.intersection(invalidated):
                self.generation += 1
                self.set_allowed(False)
            if 'LockedHint' in changed and changed['LockedHint'].value is True:
                self.locked = True
                self.saw_locked_hint = True
            return
        if message.interface == 'org.freedesktop.login1.Manager' and message.member == 'PrepareForSleep':
            self.generation += 1
            self.sleep_signal = bool(message.body[0])
            self.sleeping = self.sleep_signal
            self.set_allowed(False)
        elif message.path == self.session_path and message.interface == 'org.freedesktop.login1.Session':
            if message.member == 'Lock':
                self.generation += 1
                self.locked = True
                self.set_allowed(False)
            elif message.member == 'Unlock':
                self.generation += 1
                self.locked = False

    async def _call(self, path, interface, member, signature='', body=None):
        from dbus_next import Message, MessageType
        reply = await asyncio.wait_for(self.bus.call(Message(
            destination='org.freedesktop.login1', path=path, interface=interface,
            member=member, signature=signature, body=body or [])), timeout=0.5)
        if reply.message_type == MessageType.ERROR:
            raise RuntimeError('Session query failed')
        return reply.body

    async def _properties(self, path, interface):
        body = await self._call(path, 'org.freedesktop.DBus.Properties', 'GetAll', 's', [interface])
        return {key: value.value for key, value in body[0].items()}

    async def _refresh(self):
        generation = self.generation
        manager = '/org/freedesktop/login1'
        props = await self._properties(manager, 'org.freedesktop.login1.Manager')
        sleeping = bool(props.get('PreparingForSleep', True)) or self.sleep_signal is True
        sessions = (await self._call(manager, 'org.freedesktop.login1.Manager', 'ListSessions'))[0]
        candidates = [entry for entry in sessions if entry[1] == self.uid and entry[3] == self.seat]
        matches = []
        for entry in candidates:
            properties = await self._properties(entry[4], 'org.freedesktop.login1.Session')
            if (properties.get('Active') is True and properties.get('State') == 'active'
                    and properties.get('Remote') is False
                    and properties.get('Type') in self.session_types
                    and properties.get('Class') == 'user'
                    and properties.get('Seat', [None])[0] == self.seat
                    and properties.get('User', [None])[0] == self.uid):
                matches.append((entry[4], properties))
        if len(matches) != 1 or generation != self.generation:
            self.set_allowed(False)
            return
        self.sleeping = sleeping
        path, properties = matches[0]
        if path != self.session_path:
            self.set_allowed(False)
            self.session_path = path
            self.locked = False
            self.saw_locked_hint = False
        hint = properties.get('LockedHint')
        if hint is True:
            self.locked = True
            self.saw_locked_hint = True
        elif hint is False and self.saw_locked_hint:
            self.locked = False
            self.saw_locked_hint = False
        self.set_allowed(hint is False and not self.locked and not self.sleeping)

    async def run(self):
        from dbus_next.aio import MessageBus
        from dbus_next import BusType, Message, MessageType
        last_error = None
        while True:
            self.set_allowed(False)
            self.sleeping = True
            try:
                self.bus = await MessageBus(bus_type=BusType.SYSTEM).connect()
                owner = await self.bus.call(Message(
                    destination='org.freedesktop.DBus', path='/org/freedesktop/DBus',
                    interface='org.freedesktop.DBus', member='GetNameOwner',
                    signature='s', body=['org.freedesktop.login1']))
                if owner.message_type == MessageType.ERROR:
                    raise RuntimeError('Session manager unavailable')
                self.owner = owner.body[0]
                self.sleep_signal = None
                self.bus.add_message_handler(self._signal)
                for interface in ('org.freedesktop.login1.Manager', 'org.freedesktop.login1.Session',
                                  'org.freedesktop.DBus.Properties'):
                    reply = await self.bus.call(Message(
                        destination='org.freedesktop.DBus', path='/org/freedesktop/DBus',
                        interface='org.freedesktop.DBus', member='AddMatch', signature='s',
                        body=[f"type='signal',sender='org.freedesktop.login1',interface='{interface}'"]))
                    if reply.message_type == MessageType.ERROR:
                        raise RuntimeError('Session signal subscription failed')
                await self.bus.call(Message(
                    destination='org.freedesktop.DBus', path='/org/freedesktop/DBus',
                    interface='org.freedesktop.DBus', member='AddMatch', signature='s',
                    body=["type='signal',sender='org.freedesktop.DBus',interface='org.freedesktop.DBus',member='NameOwnerChanged',arg0='org.freedesktop.login1'"]))
                while self.bus.connected:
                    await asyncio.wait_for(self._refresh(), timeout=0.5)
                    last_error = None
                    await asyncio.sleep(0.1)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                err_name = type(exc).__name__
                if err_name != last_error:
                    LOGGER.warning('Session monitor D-Bus error (%s); retrying', err_name)
                    last_error = err_name
                self.set_allowed(False)
                await asyncio.sleep(0.5)
            finally:
                self.set_allowed(False)
                self.owner = None
                if self.bus:
                    self.bus.disconnect()
                    self.bus = None


def peer_uid(connection):
    credentials = connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize('3i'))
    return struct.unpack('3i', credentials)[1]


class InputServer:
    def __init__(self, uid, controller):
        self.uid = uid
        self.controller = controller
        self.client = None
        self._closing = False

    def close(self):
        self._closing = True
        if self.client is not None:
            self.client.close()

    async def handle(self, reader, writer):
        try:
            authorized = peer_uid(writer.get_extra_info('socket')) == self.uid
        except OSError:
            authorized = False
        if self._closing or not authorized or self.client is not None:
            if not self._closing:
                if not authorized:
                    LOGGER.warning('Rejected unauthorized client connection')
                else:
                    LOGGER.warning('Rejected duplicate client connection')
            writer.close()
            await writer.wait_closed()
            return
        self.client = writer
        self.controller.connect()
        try:
            while not self._closing:
                raw = await asyncio.wait_for(reader.readline(), timeout=CONTEXT_MAX_AGE)
                if not raw or self._closing:
                    break
                if not raw.endswith(b'\n'):
                    raise ProtocolError('Incomplete message')
                response = self.controller.update(decode_message(raw))
                writer.write(encode_message(response))
                await asyncio.wait_for(writer.drain(), timeout=0.2)
        except (OSError, TimeoutError, ValueError, TypeError, RecursionError) as exc:
            if not self._closing:
                LOGGER.warning('Client connection aborted (%s)', type(exc).__name__)
        finally:
            self.controller.disconnect()
            self.client = None
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()


async def serve(user, seat, path, session_types=('wayland', 'x11')):
    uid = pwd.getpwnam(user).pw_uid
    controller = Controller()
    monitor = SessionMonitor(uid, seat, controller.set_session_allowed, session_types=session_types)
    server_handler = InputServer(uid, controller)
    socket_path = Path(path)
    if socket_path.exists():
        socket_path.unlink()
    previous_umask = os.umask(0o117)
    try:
        server = await asyncio.start_unix_server(server_handler.handle, path=path,
                                                limit=MAX_MESSAGE_BYTES)
    finally:
        os.umask(previous_umask)
    os.chmod(path, 0o660)
    stopped = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stopped.set)

    async def watchdog():
        while True:
            controller.tick()
            await asyncio.sleep(0.05)

    tasks = [asyncio.create_task(monitor.run()), asyncio.create_task(watchdog())]
    try:
        await stopped.wait()
    finally:
        shutdown_start = time.monotonic()
        server_handler.close()
        server.close()
        if hasattr(server, 'close_clients'):
            server.close_clients()
        await server.wait_closed()
        controller.disconnect()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        socket_path.unlink(missing_ok=True)
        shutdown_elapsed = time.monotonic() - shutdown_start
        if shutdown_elapsed > 1.0:
            LOGGER.warning('Input service shutdown was slow (%.2fs)', shutdown_elapsed)


def main():
    parser = argparse.ArgumentParser(description='SwitchLang restricted input service')
    parser.add_argument('--user', required=True)
    parser.add_argument('--seat', default='seat0')
    parser.add_argument('--socket', default='/run/switchlang/control.sock')
    parser.add_argument('--session-types', default='wayland,x11', type=parse_session_types)
    arguments = parser.parse_args()
    _disable_core_dumps()
    logging.basicConfig(level=logging.WARNING, format='%(name)s: %(levelname)s: %(message)s')
    asyncio.run(serve(arguments.user, arguments.seat, arguments.socket, arguments.session_types))


if __name__ == '__main__':
    main()
