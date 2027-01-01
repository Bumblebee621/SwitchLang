"""Unprivileged tray adapter and Hyprland context relay for the input service."""

import json
import logging
import os
import pwd
import socket
import struct
import threading
import time

from core.input_context import read_context
from core.service_protocol import (
    DEFAULT_SETTINGS, MAX_MESSAGE_BYTES, ProtocolError, decode_message,
    encode_message, project_settings, validate_response,
)

logger = logging.getLogger('switchlang.service_client')


_STATUS_TEXT = {
    'ready': '',
    'inactive_session': 'Correction paused while session is inactive or locked',
    'waiting_for_desktop': 'Waiting for desktop context',
    'starting': 'Starting input service',
    'input_unavailable': 'Input service cannot access the keyboard',
    'permission_denied': 'Permission denied for input service; reboot or log out and back in to join switchlang-client',
    'disconnected': 'Input service unavailable; reconnecting',
    'disabled': '',
    'suspended': 'Correction temporarily suspended',
}


def sample_context(desktop):
    """Return bounded desktop metadata, discarding a sample if focus changes."""
    try:
        context = read_context(desktop.input_identity, desktop.get_layout)
        if context is None:
            sample_empty = getattr(desktop, 'empty_workspace_context', None)
            return sample_empty() if callable(sample_empty) else None
        if context.layout not in ('en', 'he'):
            return None
        window, pid = desktop.active_window()
        if window != context.window or type(pid) is not int or pid <= 0:
            return None
        with open(f'/proc/{pid}/comm', encoding='utf-8') as stream:
            executable = ''.join(ch for ch in stream.read(257).strip().lower() if ord(ch) >= 32)
        if (context.identity != desktop.input_identity()
                or not isinstance(window, str) or not window or len(window) > 256
                or any(ord(ch) < 32 for ch in window)
                or type(context.focus) is not int or context.focus < 0
                or len(executable) > 256):
            return None
        return {
            'window': window, 'focus': context.focus,
            'layout': context.layout, 'exe': executable,
        }
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, IndexError):
        return None


def perform_layout_request(desktop, request):
    """Apply only an authenticated service's bounded, focus-bound layout request."""
    acknowledgement = {'id': request['id'], 'ok': False}
    if time.monotonic() >= request['expires_at']:
        logger.warning('Layout switch request expired before execution')
        return acknowledgement
    context = sample_context(desktop)
    expected = (request['window'], request['focus'])
    if context is None or context.get('empty_workspace') or (context['window'], context['focus']) != expected:
        return acknowledgement
    try:
        if time.monotonic() >= request['expires_at']:
            logger.warning('Layout switch request expired before execution')
            return acknowledgement
        desktop.set_layout(request['target'])
        context = sample_context(desktop)
        acknowledgement['ok'] = (
            context is not None
            and (context['window'], context['focus']) == expected
            and context['layout'] == request['target']
        )
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, IndexError) as exc:
        logger.warning('Layout switch failed (%s)', type(exc).__name__)
    return acknowledgement


def _safe_project_settings(config, fallback=DEFAULT_SETTINGS):
    """Project config onto validated service settings, falling back on error."""
    try:
        return DEFAULT_SETTINGS | project_settings(config)
    except (ProtocolError, ValueError, TypeError) as error:
        logger.warning('Ignoring invalid service settings: %s', error)
        return dict(fallback)


class RemoteHookManager:
    """Tray-compatible controller with no keyboard devices or correction buffers."""

    def __init__(self, socket_path, config_path, config, service_user='switchlang'):
        self.socket_path = socket_path
        self.config_path = config_path
        self.service_user = service_user
        self._lock = threading.RLock()
        self._settings = _safe_project_settings(config)
        self.enabled = self._settings.get('enabled', True)
        self._suspend_duration = self._settings.get('suspend_duration_sec', 60)
        self._suspended = False
        self._status = 'disconnected'
        self._callback = None
        self._stop_event = threading.Event()
        self._thread = None
        self._connection = None
        self._file_stamp = self._config_stamp()

    @property
    def correction_status(self):
        with self._lock:
            return _STATUS_TEXT[self._status]

    @property
    def is_suspended(self):
        with self._lock:
            return self._suspended

    def set_enabled(self, enabled):
        with self._lock:
            self.enabled = bool(enabled)
            self._settings['enabled'] = self.enabled

    def apply_config(self, config):
        with self._lock:
            settings = _safe_project_settings(config, fallback=self._settings)
            self._settings = settings
            self.enabled = settings.get('enabled', True)
            self._suspend_duration = settings.get('suspend_duration_sec', 60)
            self._file_stamp = self._config_stamp()

    def set_on_suspend_callback(self, callback):
        with self._lock:
            self._callback = callback

    def _config_stamp(self):
        try:
            info = os.stat(self.config_path)
            return info.st_ino, info.st_mtime_ns, info.st_size
        except OSError:
            return None

    def _reload_config(self):
        # Blacklist edits write the settings file without emitting the UI signal.
        stamp = self._config_stamp()
        with self._lock:
            if stamp == self._file_stamp:
                return
        try:
            with open(self.config_path, encoding='utf-8') as stream:
                contents = stream.read(MAX_MESSAGE_BYTES + 1)
            if len(contents.encode('utf-8')) > MAX_MESSAGE_BYTES:
                return
            config = json.loads(contents)
            if not isinstance(config, dict):
                return
            settings = DEFAULT_SETTINGS | project_settings(config)
        except (OSError, UnicodeError, ValueError, TypeError, RecursionError):
            return
        with self._lock:
            # Preserve a tray toggle when only the blacklist was edited on disk.
            settings['enabled'] = self.enabled
            self._settings = settings
            self._suspend_duration = settings.get('suspend_duration_sec', 60)
            self._file_stamp = stamp

    def _open_connection(self):
        expected_uid = pwd.getpwnam(self.service_user).pw_uid
        connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            connection.settimeout(1.0)
            connection.connect(self.socket_path)
            credentials = connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
            _, peer_uid, _ = struct.unpack('3i', credentials)
            if peer_uid != expected_uid:
                raise PermissionError('Unexpected input service identity')
            return connection
        except Exception:
            connection.close()
            raise

    def _publish_response(self, response):
        with self._lock:
            self._status = response['status']
            suspended = response['suspended']
            changed = suspended != self._suspended
            self._suspended = suspended
            callback = self._callback
        if changed and callback:
            callback(suspended)

    def _serve_connection(self, connection, desktop):
        sent_settings = None
        acknowledgement = None
        last_layout_id = None
        last_layout_ack = None
        next_config_check = 0.0
        with connection.makefile('rb') as reader:
            while not self._stop_event.is_set():
                now = time.monotonic()
                if now >= next_config_check:
                    self._reload_config()
                    next_config_check = now + 1.0
                context = sample_context(desktop)
                message = {'version': 1, 'op': 'update', 'context': context}
                with self._lock:
                    settings = dict(self._settings)
                if settings != sent_settings:
                    message['settings'] = settings
                if acknowledgement is not None:
                    message['layout_ack'] = acknowledgement
                encoded = encode_message(message)
                connection.sendall(encoded)
                line = reader.readline(MAX_MESSAGE_BYTES + 1)
                if not line or len(line) > MAX_MESSAGE_BYTES or not line.endswith(b'\n'):
                    raise ValueError('Invalid input service frame')
                response = decode_message(line)
                validate_response(response)
                sent_settings = settings
                acknowledgement = None
                self._publish_response(response)
                if not response['active']:
                    last_layout_id = None
                    last_layout_ack = None
                request = response.get('layout_request')
                if request is not None:
                    if request['id'] != last_layout_id:
                        if response['active']:
                            last_layout_ack = perform_layout_request(desktop, request)
                        else:
                            last_layout_ack = {'id': request['id'], 'ok': False}
                        last_layout_id = request['id']
                    acknowledgement = last_layout_ack
                if not self._stop_event.is_set():
                    desktop.wait_for_context_event(0.05, self._stop_event)

    def _run(self):
        from core import desktop_hyprland

        while not self._stop_event.is_set():
            connection = None
            try:
                connection = self._open_connection()
                with self._lock:
                    self._connection = connection
                self._serve_connection(connection, desktop_hyprland)
            except PermissionError:
                with self._lock:
                    prev = self._status
                    self._status = 'permission_denied'
                if not self._stop_event.is_set() and prev != 'permission_denied':
                    logger.warning('Permission denied connecting to input service')
            except (OSError, ValueError, KeyError, TypeError, UnicodeError, IndexError) as exc:
                with self._lock:
                    prev = self._status
                    self._status = 'disconnected'
                if not self._stop_event.is_set() and prev != 'disconnected':
                    logger.warning('Input service connection lost (%s); reconnecting', type(exc).__name__)
            finally:
                if connection is not None:
                    connection.close()
                with self._lock:
                    self._connection = None
            self._stop_event.wait(0.5)
        desktop_hyprland.stop_context_tracking()

    def start(self):
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run, name='switchlang-session', daemon=True)
            self._thread.start()

    def stop(self):
        self._stop_event.set()
        with self._lock:
            connection = self._connection
            thread = self._thread
        if connection is not None:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            connection.close()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
