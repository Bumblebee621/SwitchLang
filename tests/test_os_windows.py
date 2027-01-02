"""Exercise WindowsOSBackend directly on any platform with injected fake Win32 handles."""
import ctypes
from ctypes import wintypes
from unittest import mock

import pytest

from core import os_windows
from core.os_windows import WindowsOSBackend


def _make_backend(user32=None, kernel32=None, hook_user32=None):
    u32 = user32 if user32 is not None else mock.Mock(name='user32')
    k32 = kernel32 if kernel32 is not None else mock.Mock(name='kernel32')
    hu32 = hook_user32 if hook_user32 is not None else mock.Mock(name='hook_user32')
    return WindowsOSBackend(user32=u32, kernel32=k32, hook_user32=hu32), u32, k32, hu32


@pytest.mark.parametrize('enabled', [True, False])
def test_per_window_preference(enabled):
    def query(action, param, output, flags):
        assert (action, param, flags) == (0x104E, 0, 0)
        output._obj.value = enabled
        return 1

    hu32 = mock.Mock()
    hu32.SystemParametersInfoW.side_effect = query
    backend, _, _, _ = _make_backend(hook_user32=hu32)
    assert backend.get_per_window_layout_enabled() is enabled


def test_failed_preference_query_is_unknown():
    hu32 = mock.Mock()
    hu32.SystemParametersInfoW.return_value = 0
    backend, _, _, _ = _make_backend(hook_user32=hu32)
    assert backend.get_per_window_layout_enabled() is None


def test_layout_switch_timeout_is_reported():
    u32 = mock.Mock()
    u32.GetForegroundWindow.return_value = 1
    u32.PostMessageW.return_value = 1
    u32.GetKeyboardLayout.return_value = 0x0409
    u32.GetKeyboardLayoutList.return_value = 0
    u32.GetGUIThreadInfo.return_value = False
    u32.FindWindowExW.return_value = 0
    u32.GetWindowThreadProcessId.return_value = 10

    backend, _, _, _ = _make_backend(user32=u32)
    with mock.patch.object(os_windows.time, 'sleep'), pytest.raises(TimeoutError):
        backend.toggle_layout('he')


def test_focus_events_advance_revision_even_when_returning_to_original_window():
    backend, _, _, _ = _make_backend()
    backend._focus_event_callback(0, 3, 2, 0, 0, 0, 0)
    backend._focus_event_callback(0, 3, 1, 0, 0, 0, 0)
    assert backend._focus_generation == 2


def test_context_sampling_includes_native_focus_revision():
    def fill_gui(_tid, info_ptr):
        info_ptr._obj.hwndFocus = 10
        return True

    u32 = mock.Mock()
    u32.GetForegroundWindow.return_value = 1
    u32.GetGUIThreadInfo.side_effect = fill_gui
    backend, _, _, _ = _make_backend(user32=u32)
    backend._focus_generation = 42
    assert backend._input_identity() == (1, (10, 42))


@pytest.mark.parametrize('focus_hwnd', [0, 100])
def test_uwp_frame_uses_core_window_thread_when_focus_is_missing_or_host(focus_hwnd):
    tids = {100: 664, 200: 4008}

    def fill_gui(_tid, info_ptr):
        info_ptr._obj.hwndFocus = focus_hwnd
        return True

    u32 = mock.Mock()
    u32.GetGUIThreadInfo.side_effect = fill_gui
    u32.FindWindowExW.side_effect = (
        lambda parent, after, cls, title: 200 if (parent == 100 and cls == 'Windows.UI.Core.CoreWindow') else 0
    )
    u32.GetWindowThreadProcessId.side_effect = lambda hwnd, pid: tids.get(hwnd, 0)
    backend, _, _, _ = _make_backend(user32=u32)
    assert backend._get_active_thread_id(100) == 4008


@pytest.mark.parametrize('hkl', [None, 0])
def test_get_current_layout_returns_unknown_on_null_hkl(hkl):
    u32 = mock.Mock()
    u32.GetForegroundWindow.return_value = 100
    u32.GetGUIThreadInfo.return_value = False
    u32.FindWindowExW.return_value = 0
    u32.GetWindowThreadProcessId.return_value = 1234
    u32.GetKeyboardLayout.return_value = hkl
    backend, _, _, _ = _make_backend(user32=u32)
    assert backend.get_current_layout() == 'unknown'


def test_toggle_layout_handles_null_hkl_without_type_error():
    u32 = mock.Mock()
    u32.GetForegroundWindow.return_value = 1
    u32.PostMessageW.return_value = 1
    u32.GetKeyboardLayoutList.return_value = 0
    u32.GetGUIThreadInfo.return_value = False
    u32.FindWindowExW.return_value = 0
    u32.GetWindowThreadProcessId.return_value = 10
    u32.GetKeyboardLayout.return_value = None

    backend, _, _, _ = _make_backend(user32=u32)
    with mock.patch.object(os_windows.time, 'sleep'), pytest.raises(TimeoutError):
        backend.toggle_layout('he')

    hkls = iter([None, 0x040D040D])
    u32.GetKeyboardLayout.side_effect = lambda _tid: next(hkls)
    with mock.patch.object(os_windows.time, 'sleep'):
        backend.toggle_layout('he')


def test_resolve_hkls_skips_null_entries():
    def fake_list(count, array):
        if count == 0:
            return 3
        array[0] = None
        array[1] = 0x04090409
        array[2] = 0x040D040D
        return 3

    u32 = mock.Mock()
    u32.GetKeyboardLayoutList.side_effect = fake_list
    backend, _, _, _ = _make_backend(user32=u32)
    backend._resolve_hkls()
    assert backend._cached_hkl_en == 0x04090409
    assert backend._cached_hkl_he == 0x040D040D


def test_configure_dlls_sets_argtypes_and_restype_for_handle_apis():
    backend, u32, k32, hu32 = _make_backend()

    assert u32.GetForegroundWindow.argtypes == []
    assert u32.GetWindowThreadProcessId.argtypes == [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    assert u32.GetWindowThreadProcessId.restype is wintypes.DWORD
    assert k32.OpenProcess.argtypes == [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    assert k32.OpenProcess.restype is wintypes.HANDLE
    assert k32.QueryFullProcessImageNameW.argtypes == [
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
    ]
    assert k32.QueryFullProcessImageNameW.restype is wintypes.BOOL
    assert k32.CloseHandle.argtypes == [wintypes.HANDLE]
    assert k32.CloseHandle.restype is wintypes.BOOL
    assert hu32.GetKeyState.argtypes == [ctypes.c_int]
    assert hu32.GetKeyState.restype is wintypes.SHORT
    assert hu32.CallNextHookEx.restype is wintypes.LPARAM
    assert hu32.DispatchMessageW.restype is wintypes.LPARAM
    assert os_windows.HOOKPROC._restype_ is wintypes.LPARAM

    # Verify ctypes accepts the exact call-site argument types used in WindowsOSBackend.
    assert ctypes.POINTER(wintypes.DWORD).from_param(None) is None
    pid = wintypes.DWORD(42)
    assert ctypes.POINTER(wintypes.DWORD).from_param(ctypes.byref(pid)) is not None
    buf = ctypes.create_unicode_buffer(16)
    assert wintypes.LPWSTR.from_param(buf) is not None


def test_stop_hooks_is_idempotent_and_skips_exited_threads():
    backend, _, _, hu32 = _make_backend()
    hu32.PostThreadMessageW.return_value = 1

    dead_kb = mock.Mock(ident=111)
    dead_kb.is_alive.return_value = False
    dead_mouse = mock.Mock(ident=222)
    dead_mouse.is_alive.return_value = False
    backend._hook_thread = dead_kb
    backend._mouse_thread = dead_mouse

    backend.stop_hooks()
    hu32.PostThreadMessageW.assert_not_called()
    assert backend._hook_thread is None
    assert backend._mouse_thread is None


def test_start_hooks_rejects_reentry_while_active():
    backend, _, _, _ = _make_backend()
    backend._running = True
    with pytest.raises(RuntimeError, match='already active'):
        backend.start_hooks(mock.Mock(), mock.Mock())


def test_stop_hooks_retains_callbacks_if_thread_does_not_exit():
    backend, _, _, hu32 = _make_backend()
    hu32.PostThreadMessageW.return_value = 1
    stuck = mock.Mock(ident=333)
    stuck.is_alive.return_value = True
    cb = mock.Mock(return_value=False)
    backend._on_key = cb
    backend._on_click = cb
    backend._hook_thread = stuck
    backend._running = True

    backend.stop_hooks()
    assert backend._on_key is cb
    assert backend._on_click is cb


def test_kb_hook_callback_respects_injected_flag_and_blocking():
    backend, _, _, hu32 = _make_backend()
    hu32.CallNextHookEx.return_value = 7
    on_key = mock.Mock(return_value=True)
    backend._on_key = on_key
    backend._hook_id = 99

    injected = os_windows.KBDLLHOOKSTRUCT(vkCode=0x41, flags=os_windows.LLKHF_INJECTED)
    res_inj = backend._kb_hook_callback(
        os_windows.HC_ACTION, os_windows.WM_KEYDOWN, ctypes.addressof(injected)
    )
    assert res_inj == 7
    on_key.assert_not_called()

    physical = os_windows.KBDLLHOOKSTRUCT(vkCode=0x41, flags=0)
    res_block = backend._kb_hook_callback(
        os_windows.HC_ACTION, os_windows.WM_KEYDOWN, ctypes.addressof(physical)
    )
    assert res_block == 1
    on_key.assert_called_once_with(0x41, True)


def test_is_caps_lock_and_password_field_use_hook_user32():
    backend, _, _, hu32 = _make_backend()
    hu32.GetKeyState.return_value = 1
    assert backend.is_caps_lock_on() is True

    def fill_gui(_tid, info_ptr):
        info_ptr._obj.hwndFocus = 55
        return True

    hu32.GetGUIThreadInfo.side_effect = fill_gui
    hu32.GetWindowLongW.return_value = 0x0020  # ES_PASSWORD
    assert backend.is_password_field_active() is True


def test_get_foreground_exe_reads_process_image_name():
    backend, u32, k32, _ = _make_backend()
    u32.GetForegroundWindow.return_value = 10

    def fill_pid(_hwnd, pid_ptr):
        pid_ptr._obj.value = 4242
        return 1

    def fill_name(_handle, _flags, buf, _size_ptr):
        buf.value = 'C:\\Windows\\System32\\Notepad.EXE'
        return 1

    u32.GetWindowThreadProcessId.side_effect = fill_pid
    k32.OpenProcess.return_value = 777
    k32.QueryFullProcessImageNameW.side_effect = fill_name
    assert backend.get_foreground_exe() == 'notepad.exe'
    k32.CloseHandle.assert_called_once_with(777)


def _capture_send_inputs(u32):
    batches = []

    def fake_send_input(count, inputs, size):
        assert size == ctypes.sizeof(os_windows.INPUT)
        batch = []
        for i in range(count):
            inp = inputs[i]
            assert inp.type == os_windows.INPUT_KEYBOARD
            ki = inp.union.ki
            batch.append((ki.wVk, ki.wScan, ki.dwFlags))
        batches.append(batch)
        return count

    u32.SendInput.side_effect = fake_send_input
    return batches


def test_send_backspaces_emits_down_and_up_pairs():
    backend, u32, _, _ = _make_backend()
    batches = _capture_send_inputs(u32)

    backend.send_backspaces(0)
    assert batches == []

    backend.send_backspaces(2)
    assert batches == [[
        (os_windows.VK_BACK, 0, 0),
        (os_windows.VK_BACK, 0, os_windows.KEYEVENTF_KEYUP),
        (os_windows.VK_BACK, 0, 0),
        (os_windows.VK_BACK, 0, os_windows.KEYEVENTF_KEYUP),
    ]]


def test_toggle_caps_lock_emits_capital_down_and_up():
    backend, u32, _, _ = _make_backend()
    batches = _capture_send_inputs(u32)

    backend.toggle_caps_lock()
    assert batches == [[
        (os_windows.VK_CAPITAL, 0, 0),
        (os_windows.VK_CAPITAL, 0, os_windows.KEYEVENTF_KEYUP),
    ]]


def test_send_vk_key_wraps_shifted_press_in_shift_down_and_up():
    backend, u32, _, _ = _make_backend()
    batches = _capture_send_inputs(u32)

    backend.send_vk_key(0x41, shift=False)
    backend.send_vk_key(0x41, shift=True)
    assert batches == [
        [
            (0x41, 0, 0),
            (0x41, 0, os_windows.KEYEVENTF_KEYUP),
        ],
        [
            (os_windows.VK_SHIFT, 0, 0),
            (0x41, 0, 0),
            (0x41, 0, os_windows.KEYEVENTF_KEYUP),
            (os_windows.VK_SHIFT, 0, os_windows.KEYEVENTF_KEYUP),
        ],
    ]


def test_send_string_as_keys_handles_unshifted_shifted_and_unicode_fallback():
    backend, u32, _, _ = _make_backend()
    batches = _capture_send_inputs(u32)

    backend.send_string_as_keys('aA€', 'en')
    assert batches == [
        [
            (0x41, 0, 0),
            (0x41, 0, os_windows.KEYEVENTF_KEYUP),
        ],
        [
            (os_windows.VK_SHIFT, 0, 0),
            (0x41, 0, 0),
            (0x41, 0, os_windows.KEYEVENTF_KEYUP),
            (os_windows.VK_SHIFT, 0, os_windows.KEYEVENTF_KEYUP),
        ],
        [
            (0, ord('€'), os_windows.KEYEVENTF_UNICODE),
            (0, ord('€'), os_windows.KEYEVENTF_UNICODE | os_windows.KEYEVENTF_KEYUP),
        ],
    ]


def test_toggle_layout_noop_when_no_foreground_window():
    backend, u32, _, _ = _make_backend()
    u32.GetForegroundWindow.return_value = 0

    backend.toggle_layout('he')
    u32.PostMessageW.assert_not_called()


def test_toggle_layout_raises_when_post_message_fails():
    backend, u32, _, _ = _make_backend()
    u32.GetForegroundWindow.return_value = 10
    u32.GetKeyboardLayoutList.return_value = 0
    u32.PostMessageW.return_value = 0

    with pytest.raises(RuntimeError, match='rejected'):
        backend.toggle_layout('he')


def test_toggle_layout_raises_when_focus_changes_mid_wait():
    backend, u32, _, _ = _make_backend()
    u32.GetForegroundWindow.side_effect = [10, 20]
    u32.GetKeyboardLayoutList.return_value = 0
    u32.GetGUIThreadInfo.return_value = False
    u32.FindWindowExW.return_value = 0
    u32.GetWindowThreadProcessId.return_value = 100
    u32.PostMessageW.return_value = 1

    with pytest.raises(RuntimeError, match='Focus changed'):
        backend.toggle_layout('he')


@pytest.mark.parametrize('target,expected_hkl,returned_hkl', [
    ('en', os_windows.HKL_EN_US, 0x04090409),
    ('he', os_windows.HKL_HE, 0x040D040D),
])
def test_toggle_layout_uses_fallback_hkl_constants(target, expected_hkl, returned_hkl):
    backend, u32, _, _ = _make_backend()
    u32.GetForegroundWindow.return_value = 10
    u32.GetKeyboardLayoutList.return_value = 0
    u32.GetGUIThreadInfo.return_value = False
    u32.FindWindowExW.return_value = 0
    u32.GetWindowThreadProcessId.return_value = 100
    u32.PostMessageW.return_value = 1
    u32.GetKeyboardLayout.return_value = returned_hkl

    backend.toggle_layout(target)
    u32.PostMessageW.assert_called_once_with(10, os_windows.WM_INPUTLANGCHANGEREQUEST, 0, expected_hkl)


@pytest.mark.parametrize('hwnd,hkl,expected', [
    (0, 0x04090409, 'unknown'),
    (100, 0x04090409, 'en'),
    (100, 0x08090809, 'en'),
    (100, 0x040D040D, 'he'),
    (100, 0x040C040C, 'unknown'),
])
def test_get_current_layout_decoding(hwnd, hkl, expected):
    backend, u32, _, _ = _make_backend()
    u32.GetForegroundWindow.return_value = hwnd
    u32.GetGUIThreadInfo.return_value = False
    u32.FindWindowExW.return_value = 0
    u32.GetWindowThreadProcessId.return_value = 1234
    u32.GetKeyboardLayout.return_value = hkl

    assert backend.get_current_layout() == expected


@pytest.mark.parametrize('n_code,w_param,expected_down', [
    (os_windows.HC_ACTION, 0x0101, False),  # WM_KEYUP
    (os_windows.HC_ACTION, os_windows.WM_SYSKEYDOWN, True),
    (-1, os_windows.WM_KEYDOWN, None),
])
def test_kb_hook_callback_message_types_and_ncode(n_code, w_param, expected_down):
    backend, _, _, hu32 = _make_backend()
    hu32.CallNextHookEx.return_value = 11
    on_key = mock.Mock(return_value=False)
    backend._on_key = on_key
    backend._hook_id = 99

    event = os_windows.KBDLLHOOKSTRUCT(vkCode=0x42, flags=0)
    res = backend._kb_hook_callback(n_code, w_param, ctypes.addressof(event))

    assert res == 11
    if expected_down is None:
        on_key.assert_not_called()
    else:
        on_key.assert_called_once_with(0x42, expected_down)


@pytest.mark.parametrize('n_code,w_param,should_click', [
    (os_windows.HC_ACTION, os_windows.WM_LBUTTONDOWN, True),
    (os_windows.HC_ACTION, os_windows.WM_RBUTTONDOWN, True),
    (os_windows.HC_ACTION, os_windows.WM_XBUTTONDOWN, True),
    (os_windows.HC_ACTION, os_windows.WM_MBUTTONDOWN, False),
    (-1, os_windows.WM_LBUTTONDOWN, False),
])
def test_mouse_hook_callback_filters_click_events(n_code, w_param, should_click):
    backend, _, _, hu32 = _make_backend()
    hu32.CallNextHookEx.return_value = 13
    on_click = mock.Mock()
    backend._on_click = on_click
    backend._mouse_hook_id = 77

    res = backend._mouse_hook_callback(n_code, w_param, 0)

    assert res == 13
    if should_click:
        on_click.assert_called_once_with()
    else:
        on_click.assert_not_called()


def test_release_shift_sends_left_and_right_shift_keyups():
    backend, u32, _, _ = _make_backend()
    sent = []

    def capture(n, arr, _size):
        for i in range(n):
            ki = arr[i].union.ki
            sent.append((ki.wVk, ki.dwFlags))
        return n

    u32.SendInput.side_effect = capture

    backend.release_shift()

    assert sent == [
        (0xA0, os_windows.KEYEVENTF_KEYUP),
        (0xA1, os_windows.KEYEVENTF_KEYUP),
    ]
