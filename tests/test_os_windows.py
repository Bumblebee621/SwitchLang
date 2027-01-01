"""Exercise the Win32 query logic without loading user32 on Linux."""
import ast
import ctypes
from ctypes import wintypes
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest


def windows_function(name, **namespace):
    tree = ast.parse((Path(__file__).parents[1] / 'core/os_windows.py').read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    scope = dict(ctypes=ctypes, wintypes=wintypes)
    scope.update(namespace)
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'os_windows.py', 'exec'), scope)
    return scope[name]


@pytest.mark.parametrize('enabled', [True, False])
def test_per_window_preference(enabled):
    def query(action, param, output, flags):
        assert (action, param, flags) == (0x104E, 0, 0)
        output._obj.value = enabled
        return 1
    query = windows_function('get_per_window_layout_enabled',
                             _user32=SimpleNamespace(SystemParametersInfoW=query))
    assert query() is enabled


def test_failed_preference_query_is_unknown():
    query = windows_function('get_per_window_layout_enabled',
                             _user32=SimpleNamespace(SystemParametersInfoW=mock.Mock(return_value=0)))
    assert query() is None


def test_layout_switch_timeout_is_reported():
    toggle = windows_function('toggle_layout',
        user32=SimpleNamespace(GetForegroundWindow=lambda: 1,
            PostMessageW=mock.Mock(return_value=1), GetKeyboardLayout=lambda tid: 0x0409),
        _resolve_hkls=lambda: None, _cached_hkl_en=0x0409, _cached_hkl_he=0x040D,
        _get_active_thread_id=lambda hwnd: 10, WM_INPUTLANGCHANGEREQUEST=0x50,
        time=SimpleNamespace(sleep=lambda duration: None))
    with pytest.raises(TimeoutError):
        toggle('he')


def test_focus_events_advance_revision_even_when_returning_to_original_window():
    callback = windows_function('_focus_event_callback', _focus_generation=0)
    callback(0, 3, 2, 0, 0, 0, 0)
    callback(0, 3, 1, 0, 0, 0, 0)
    assert callback.__globals__['_focus_generation'] == 2


def test_context_sampling_includes_native_focus_revision():
    identity = windows_function('_input_identity', _focus_generation=42,
        GUITHREADINFO=lambda **kw: SimpleNamespace(hwndFocus=10),
        ctypes=SimpleNamespace(sizeof=lambda t: 1, byref=lambda v: v),
        user32=SimpleNamespace(GetForegroundWindow=lambda: 1,
                              GetGUIThreadInfo=lambda *args: True))
    assert identity() == (1, (10, 42))


@pytest.mark.parametrize('focus_hwnd', [0, 100])
def test_uwp_frame_uses_core_window_thread_when_focus_is_missing_or_host(focus_hwnd):
    tids = {100: 664, 200: 4008}
    get_tid = windows_function('_get_active_thread_id',
        GUITHREADINFO=lambda **kw: SimpleNamespace(hwndFocus=focus_hwnd),
        ctypes=SimpleNamespace(sizeof=lambda t: 1, byref=lambda v: v),
        user32=SimpleNamespace(
            GetGUIThreadInfo=lambda *args: True,
            FindWindowExW=lambda parent, after, cls, title: 200 if (parent == 100 and cls == 'Windows.UI.Core.CoreWindow') else 0,
            GetWindowThreadProcessId=lambda hwnd, pid: tids.get(hwnd, 0),
        ))
    assert get_tid(100) == 4008


@pytest.mark.parametrize('hkl', [None, 0])
def test_get_current_layout_returns_unknown_on_null_hkl(hkl):
    get_layout = windows_function('get_current_layout',
        user32=SimpleNamespace(GetForegroundWindow=lambda: 100, GetKeyboardLayout=lambda tid: hkl),
        _get_active_thread_id=lambda hwnd: 1234)
    assert get_layout() == 'unknown'


def test_toggle_layout_handles_null_hkl_without_type_error():
    toggle = windows_function('toggle_layout',
        user32=SimpleNamespace(GetForegroundWindow=lambda: 1,
            PostMessageW=mock.Mock(return_value=1), GetKeyboardLayout=lambda tid: None),
        _resolve_hkls=lambda: None, _cached_hkl_en=0x0409, _cached_hkl_he=0x040D,
        _get_active_thread_id=lambda hwnd: 10, WM_INPUTLANGCHANGEREQUEST=0x50,
        time=SimpleNamespace(sleep=lambda duration: None))
    with pytest.raises(TimeoutError):
        toggle('he')

    hkls = iter([None, 0x040D040D])
    toggle_recover = windows_function('toggle_layout',
        user32=SimpleNamespace(GetForegroundWindow=lambda: 1,
            PostMessageW=mock.Mock(return_value=1), GetKeyboardLayout=lambda tid: next(hkls)),
        _resolve_hkls=lambda: None, _cached_hkl_en=0x0409, _cached_hkl_he=0x040D,
        _get_active_thread_id=lambda hwnd: 10, WM_INPUTLANGCHANGEREQUEST=0x50,
        time=SimpleNamespace(sleep=lambda duration: None))
    toggle_recover('he')


def test_resolve_hkls_skips_null_entries():
    def fake_list(count, array):
        if count == 0:
            return 3
        array[0] = None
        array[1] = 0x04090409
        array[2] = 0x040D040D
        return 3

    resolve = windows_function('_resolve_hkls',
        _cached_hkl_en=None, _cached_hkl_he=None,
        user32=SimpleNamespace(GetKeyboardLayoutList=fake_list))
    resolve()
    assert resolve.__globals__['_cached_hkl_en'] == 0x04090409
    assert resolve.__globals__['_cached_hkl_he'] == 0x040D040D


def test_ctypes_argtypes_and_restype_declared_for_handle_apis():
    tree = ast.parse((Path(__file__).parents[1] / 'core/os_windows.py').read_text())
    assigned = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Attribute)
                        and isinstance(target.value.value, ast.Name)):
                    assigned.add((target.value.value.id, target.value.attr, target.attr))

    for lib, func in [
        ('user32', 'GetWindowThreadProcessId'),
        ('kernel32', 'OpenProcess'),
        ('kernel32', 'QueryFullProcessImageNameW'),
        ('kernel32', 'CloseHandle'),
    ]:
        assert (lib, func, 'argtypes') in assigned, f'Missing {lib}.{func}.argtypes'
        assert (lib, func, 'restype') in assigned, f'Missing {lib}.{func}.restype'

    # Verify ctypes accepts the exact call-site argument types used in os_windows.py.
    assert ctypes.POINTER(wintypes.DWORD).from_param(None) is None
    pid = wintypes.DWORD(42)
    assert ctypes.POINTER(wintypes.DWORD).from_param(ctypes.byref(pid)) is not None
    buf = ctypes.create_unicode_buffer(16)
    assert wintypes.LPWSTR.from_param(buf) is not None
