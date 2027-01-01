"""
desktop_hyprland.py — active layout and focused window through Hyprland's IPC socket.
"""

import json
import logging
import os
import select
import socket
import threading
import time

from core.keymap import XKB_LAYOUT_LANG

logger = logging.getLogger('switchlang.desktop')

_SOCKET = os.path.join(os.environ.get('XDG_RUNTIME_DIR', ''), 'hypr',
                       os.environ.get('HYPRLAND_INSTANCE_SIGNATURE', ''), '.socket.sock')

# Hyprland's name for os_linux's virtual keyboard. Every keystroke goes through
# it, so its layout is the one that matters.
_OWN_KEYBOARD = 'switchlang-virtual-keyboard'
_focus_socket = None
_focus_pending = b''
_focus_generation = 0
_focus_lock = threading.Lock()


def _drain_focus_events():
    """Remember every observed focus transition, including A -> B -> A.

    Returns True if a focus or layout transition was observed.
    """
    global _focus_socket, _focus_pending, _focus_generation
    changed = False
    if _focus_socket is None:
        stream = socket.socket(socket.AF_UNIX)
        try:
            stream.settimeout(0.02)
            stream.connect(os.path.join(os.path.dirname(_SOCKET), '.socket2.sock'))
            stream.setblocking(False)
        except OSError:
            stream.close()
            return False
        _focus_socket = stream
        _focus_generation += 1
        changed = True
    try:
        while True:
            chunk = _focus_socket.recv(65536)
            if not chunk:
                raise ConnectionError('Hyprland event stream closed')
            _focus_pending += chunk
            while b'\n' in _focus_pending:
                line, _focus_pending = _focus_pending.split(b'\n', 1)
                if line.startswith(b'activewindowv2>>'):
                    _focus_generation += 1
                    changed = True
                elif line.startswith(b'activelayout>>'):
                    changed = True
    except BlockingIOError:
        pass
    except OSError as exc:
        logger.warning('Hyprland focus event stream dropped (%s); reconnecting', type(exc).__name__)
        _focus_socket.close()
        _focus_socket = None
        _focus_pending = b''
        _focus_generation += 1
        changed = True
    return changed


def wait_for_context_event(timeout, stop_event):
    """Wait up to timeout seconds for a Hyprland focus or layout event."""
    deadline = time.monotonic() + timeout
    while not stop_event.is_set():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        with _focus_lock:
            sock = _focus_socket
        if sock is None:
            stop_event.wait(remaining)
            return False
        try:
            if not select.select([sock], [], [], remaining)[0]:
                return False
        except (OSError, ValueError):
            return False
        with _focus_lock:
            if _drain_focus_events():
                return True
    return False


def input_identity():
    with _focus_lock:
        _drain_focus_events()
        if _focus_socket is None:
            return None, None
        return active_window()[0], _focus_generation


def stop_context_tracking():
    global _focus_socket, _focus_pending
    with _focus_lock:
        if _focus_socket is not None:
            _focus_socket.close()
        _focus_socket = None
        _focus_pending = b''


def _ipc(command):
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(0.02)  # also queried before keys: a stalled desktop must fail open promptly
        s.connect(_SOCKET)
        s.sendall(command.encode())
        reply = b''
        while chunk := s.recv(65536):
            reply += chunk
    return reply.decode()


def _keyboard():
    keyboards = json.loads(_ipc('j/devices'))['keyboards']
    matches = [k for k in keyboards if k['name'] == _OWN_KEYBOARD] or [k for k in keyboards if k['main']]
    if not matches:
        raise RuntimeError('Hyprland reports no keyboard')
    return matches[0]


def _langs(keyboard):
    return [XKB_LAYOUT_LANG.get(code) for code in keyboard['layout'].split(',')]


def get_layout():
    keyboard = _keyboard()
    langs = _langs(keyboard)
    idx = keyboard['active_layout_index']
    if type(idx) is not int or not 0 <= idx < len(langs):
        return 'unknown'
    return langs[idx] or 'unknown'


def set_layout(target):
    _ipc(f'switchxkblayout all {_langs(_keyboard()).index(target)}')
    for _ in range(10):  # wait up to 100 ms for it to apply, like the Windows path
        if get_layout() == target:
            return
        time.sleep(0.01)
    raise TimeoutError(f'Hyprland layout did not switch to {target}')


def prepare():
    """Raise RuntimeError at startup if the keyboard lacks the en/he layouts."""
    if not {'en', 'he'} <= set(_langs(_keyboard())):
        raise RuntimeError('SwitchLang needs both "us" and "il" in Hyprland\'s input:kb_layout.')


def active_window():
    """(window address, pid) of the focused window; (None, 0) if nothing has focus."""
    window = json.loads(_ipc('j/activewindow'))
    return window.get('address'), window.get('pid', 0)


def empty_workspace_context():
    """Confirm an empty workspace while the focus event stream remains available."""
    identity = input_identity()
    if identity[0] is not None or type(identity[1]) is not int:
        return None
    workspace = json.loads(_ipc('j/activeworkspace'))
    layout = get_layout()
    if (type(workspace.get('id')) is not int or workspace['id'] <= 0
            or workspace.get('windows') != 0 or layout not in ('en', 'he')
            or identity != input_identity()
            or workspace != json.loads(_ipc('j/activeworkspace'))):
        return None
    return {'window': None, 'focus': identity[1], 'layout': layout,
            'exe': '', 'empty_workspace': True}
