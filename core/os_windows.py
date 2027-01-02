"""
os_windows.py — Windows OSBackend adapter (Win32 via ctypes).

Low-level keyboard/mouse hooks (WH_KEYBOARD_LL / WH_MOUSE_LL), key injection
(SendInput), keyboard layout switching (HKL), foreground-window and password
field detection. All DLL loading and state live on WindowsOSBackend instances
with zero import-time native FFI side effects.
"""

import ctypes
import ctypes.wintypes as wintypes
import logging
import ntpath
import threading
import time

from core.keymap import CHAR_TO_VK_EN, CHAR_TO_VK_HE
from core.osapi import read_context

logger = logging.getLogger('switchlang.os_windows')

# Hook constants
WH_KEYBOARD_LL = 13
WH_MOUSE_LL = 14
WM_KEYDOWN = 0x0100
WM_SYSKEYDOWN = 0x0104
WM_QUIT = 0x0012
HC_ACTION = 0

# Mouse event constants
WM_LBUTTONDOWN = 0x0201
WM_RBUTTONDOWN = 0x0204
WM_MBUTTONDOWN = 0x0207
WM_XBUTTONDOWN = 0x020B

# Flag to detect injected keys (bit 4 in KBDLLHOOKSTRUCT.flags)
LLKHF_INJECTED = 0x00000010

# Windows constants
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
VK_BACK = 0x08
VK_SHIFT = 0x10
VK_LSHIFT = 0xA0
VK_RSHIFT = 0xA1
VK_CAPITAL = 0x14
WM_INPUTLANGCHANGEREQUEST = 0x0050
KEYEVENTF_EXTENDEDKEY = 0x0001

# Hebrew and English HKL handles
HKL_EN_US = 0x04090409
HKL_HE = 0x040D040D

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

# WINFUNCTYPE (stdcall) on Windows; CFUNCTYPE fallback lets tests import this module on Linux.
_CALLBACK_FACTORY = getattr(ctypes, 'WINFUNCTYPE', ctypes.CFUNCTYPE)

HOOKPROC = _CALLBACK_FACTORY(
    wintypes.LPARAM,
    ctypes.c_int,
    wintypes.WPARAM,
    wintypes.LPARAM,
)

WINEVENTPROC = _CALLBACK_FACTORY(
    None,
    wintypes.HANDLE,
    wintypes.DWORD,
    wintypes.HWND,
    wintypes.LONG,
    wintypes.LONG,
    wintypes.DWORD,
    wintypes.DWORD,
)


class KBDLLHOOKSTRUCT(ctypes.Structure):
    """Low-level keyboard hook structure from Windows API."""
    _fields_ = [
        ('vkCode', wintypes.DWORD),
        ('scanCode', wintypes.DWORD),
        ('flags', wintypes.DWORD),
        ('time', wintypes.DWORD),
        ('dwExtraInfo', ctypes.POINTER(ctypes.c_ulong)),
    ]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ('dx', wintypes.LONG),
        ('dy', wintypes.LONG),
        ('mouseData', wintypes.DWORD),
        ('dwFlags', wintypes.DWORD),
        ('time', wintypes.DWORD),
        ('dwExtraInfo', ctypes.POINTER(ctypes.c_ulong)),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ('wVk', wintypes.WORD),
        ('wScan', wintypes.WORD),
        ('dwFlags', wintypes.DWORD),
        ('time', wintypes.DWORD),
        ('dwExtraInfo', ctypes.POINTER(ctypes.c_ulong)),
    ]


class INPUT(ctypes.Structure):
    class _INPUT_UNION(ctypes.Union):
        _fields_ = [
            ('ki', KEYBDINPUT),
            ('mi', MOUSEINPUT),
        ]

    _fields_ = [
        ('type', wintypes.DWORD),
        ('union', _INPUT_UNION),
    ]


class GUITHREADINFO(ctypes.Structure):
    """GUI thread information used to detect focused control properties."""
    _fields_ = [
        ('cbSize', wintypes.DWORD),
        ('flags', wintypes.DWORD),
        ('hwndActive', wintypes.HWND),
        ('hwndFocus', wintypes.HWND),
        ('hwndCapture', wintypes.HWND),
        ('hwndMenuOwner', wintypes.HWND),
        ('hwndMoveSize', wintypes.HWND),
        ('hwndCaret', wintypes.HWND),
        ('rcCaret', wintypes.RECT),
    ]


_EXTRA_INFO = ctypes.pointer(ctypes.c_ulong(0))


def _make_key_input(vk=0, scan=0, flags=0):
    """Create an INPUT structure for a keyboard event."""
    inp = INPUT()
    inp.type = INPUT_KEYBOARD
    inp.union.ki.wVk = vk
    inp.union.ki.wScan = scan
    inp.union.ki.dwFlags = flags
    inp.union.ki.time = 0
    inp.union.ki.dwExtraInfo = _EXTRA_INFO
    return inp


class WindowsOSBackend:
    """Instantiable Windows OSBackend binding Win32 DLLs and owning hook threads."""

    check_context_on_key = True

    def __init__(self, user32=None, kernel32=None, hook_user32=None):
        if hook_user32 is None:
            hook_user32 = user32 if user32 is not None else ctypes.WinDLL('user32', use_last_error=True)
        if user32 is None:
            user32 = ctypes.windll.user32
        if kernel32 is None:
            kernel32 = ctypes.windll.kernel32

        self._hook_user32 = hook_user32
        self._user32 = user32
        self._kernel32 = kernel32
        self._configure_dlls()

        self._cached_hkl_en = None
        self._cached_hkl_he = None
        self._focus_generation = 0
        self._focus_proc = None

        self._on_key = None
        self._on_click = None
        self._running = False

        self._hook_id = None
        self._hook_proc = None
        self._hook_thread = None
        self._mouse_hook_id = None
        self._mouse_hook_proc = None
        self._mouse_thread = None

    def _configure_dlls(self):
        u32 = self._user32
        hu32 = self._hook_user32
        k32 = self._kernel32

        u32.GetForegroundWindow.argtypes = []
        u32.GetForegroundWindow.restype = wintypes.HWND
        u32.GetKeyboardLayout.argtypes = [wintypes.DWORD]
        u32.GetKeyboardLayout.restype = wintypes.HKL
        u32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        u32.GetWindowThreadProcessId.restype = wintypes.DWORD
        u32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        u32.PostMessageW.restype = wintypes.BOOL
        u32.GetKeyboardLayoutList.argtypes = [ctypes.c_int, ctypes.POINTER(wintypes.HKL)]
        u32.GetKeyboardLayoutList.restype = ctypes.c_int
        u32.FindWindowExW.argtypes = [wintypes.HWND, wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR]
        u32.FindWindowExW.restype = wintypes.HWND
        u32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
        u32.SendInput.restype = wintypes.UINT
        u32.GetGUIThreadInfo.argtypes = [wintypes.DWORD, ctypes.POINTER(GUITHREADINFO)]
        u32.GetGUIThreadInfo.restype = wintypes.BOOL

        hu32.SystemParametersInfoW.argtypes = [wintypes.UINT, wintypes.UINT, wintypes.LPVOID, wintypes.UINT]
        hu32.SystemParametersInfoW.restype = wintypes.BOOL
        hu32.SetWinEventHook.argtypes = [
            wintypes.DWORD, wintypes.DWORD, wintypes.HMODULE,
            WINEVENTPROC, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
        ]
        hu32.SetWinEventHook.restype = wintypes.HANDLE
        hu32.UnhookWinEvent.argtypes = [wintypes.HANDLE]
        hu32.UnhookWinEvent.restype = wintypes.BOOL
        hu32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
        hu32.SetWindowsHookExW.restype = wintypes.HHOOK
        hu32.CallNextHookEx.argtypes = [wintypes.HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
        hu32.CallNextHookEx.restype = wintypes.LPARAM
        hu32.UnhookWindowsHookEx.argtypes = [wintypes.HHOOK]
        hu32.UnhookWindowsHookEx.restype = wintypes.BOOL
        hu32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
        hu32.GetMessageW.restype = wintypes.BOOL
        hu32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
        hu32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
        hu32.DispatchMessageW.restype = wintypes.LPARAM
        hu32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        hu32.PostThreadMessageW.restype = wintypes.BOOL
        hu32.GetKeyState.argtypes = [ctypes.c_int]
        hu32.GetKeyState.restype = wintypes.SHORT
        hu32.GetGUIThreadInfo.argtypes = [wintypes.DWORD, ctypes.POINTER(GUITHREADINFO)]
        hu32.GetGUIThreadInfo.restype = wintypes.BOOL
        hu32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
        hu32.GetWindowLongW.restype = wintypes.LONG

        k32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        k32.GetModuleHandleW.restype = wintypes.HMODULE
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.QueryFullProcessImageNameW.argtypes = [
            wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
        ]
        k32.QueryFullProcessImageNameW.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL

    # ----- Key Injection -----------------------------------------------------

    def _send_inputs(self, inputs):
        n = len(inputs)
        arr = (INPUT * n)(*inputs)
        self._user32.SendInput(n, arr, ctypes.sizeof(INPUT))

    def send_backspaces(self, count):
        inputs = []
        for _ in range(count):
            inputs.append(_make_key_input(vk=VK_BACK))
            inputs.append(_make_key_input(vk=VK_BACK, flags=KEYEVENTF_KEYUP))
        if inputs:
            self._send_inputs(inputs)

    def toggle_caps_lock(self):
        self._send_inputs([
            _make_key_input(vk=VK_CAPITAL),
            _make_key_input(vk=VK_CAPITAL, flags=KEYEVENTF_KEYUP),
        ])

    def release_shift(self):
        self._send_inputs([
            _make_key_input(vk=VK_LSHIFT, flags=KEYEVENTF_KEYUP),
            _make_key_input(vk=VK_RSHIFT, flags=KEYEVENTF_KEYUP),
        ])

    def send_vk_key(self, vk, shift=False):
        inputs = []
        if shift:
            inputs.append(_make_key_input(vk=VK_SHIFT))
        inputs.append(_make_key_input(vk=vk))
        inputs.append(_make_key_input(vk=vk, flags=KEYEVENTF_KEYUP))
        if shift:
            inputs.append(_make_key_input(vk=VK_SHIFT, flags=KEYEVENTF_KEYUP))
        self._send_inputs(inputs)

    def send_string_as_keys(self, text, layout):
        """Send text as real VK key events through the active OS keyboard layout."""
        table = CHAR_TO_VK_EN if layout == 'en' else CHAR_TO_VK_HE
        for ch in text:
            entry = table.get(ch)
            if entry:
                vk, shifted = entry
                inputs = []
                if shifted:
                    inputs.append(_make_key_input(vk=VK_SHIFT))
                inputs.append(_make_key_input(vk=vk))
                inputs.append(_make_key_input(vk=vk, flags=KEYEVENTF_KEYUP))
                if shifted:
                    inputs.append(_make_key_input(vk=VK_SHIFT, flags=KEYEVENTF_KEYUP))
                self._send_inputs(inputs)
            else:
                code = ord(ch)
                self._send_inputs([
                    _make_key_input(scan=code, flags=KEYEVENTF_UNICODE),
                    _make_key_input(scan=code, flags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP),
                ])

    # ----- Keyboard Layout (HKL) ---------------------------------------------

    def _resolve_hkls(self):
        if self._cached_hkl_en and self._cached_hkl_he:
            return
        count = self._user32.GetKeyboardLayoutList(0, None)
        if count == 0:
            return
        hkl_array = (wintypes.HKL * count)()
        self._user32.GetKeyboardLayoutList(count, hkl_array)
        for hkl in hkl_array:
            if not hkl:
                continue
            lang_id = ctypes.c_ulong(hkl).value & 0xFFFF
            primary_lang = lang_id & 0x03FF
            if lang_id == 0x0409:
                self._cached_hkl_en = hkl
            elif lang_id == 0x040D:
                self._cached_hkl_he = hkl
            if not self._cached_hkl_en and primary_lang == 0x09:
                self._cached_hkl_en = hkl
            if not self._cached_hkl_he and primary_lang == 0x0D:
                self._cached_hkl_he = hkl

    def _get_active_thread_id(self, hwnd):
        """Retrieve thread ID of the focused control, UWP CoreWindow, or fallback to hwnd."""
        gui_info = GUITHREADINFO(cbSize=ctypes.sizeof(GUITHREADINFO))
        if (self._user32.GetGUIThreadInfo(0, ctypes.byref(gui_info))
                and gui_info.hwndFocus and gui_info.hwndFocus != hwnd):
            tid = self._user32.GetWindowThreadProcessId(gui_info.hwndFocus, None)
            if tid:
                return tid
        if hwnd:
            core_hwnd = self._user32.FindWindowExW(hwnd, 0, 'Windows.UI.Core.CoreWindow', None)
            if core_hwnd:
                tid = self._user32.GetWindowThreadProcessId(core_hwnd, None)
                if tid:
                    return tid
        return self._user32.GetWindowThreadProcessId(hwnd, None) if hwnd else 0

    def toggle_layout(self, target_layout):
        hwnd = self._user32.GetForegroundWindow()
        if not hwnd:
            return

        self._resolve_hkls()
        hkl = self._cached_hkl_en if target_layout == 'en' else self._cached_hkl_he
        if not hkl:
            hkl = HKL_EN_US if target_layout == 'en' else HKL_HE

        if not self._user32.PostMessageW(hwnd, WM_INPUTLANGCHANGEREQUEST, 0, hkl):
            raise RuntimeError('Windows rejected the input-language request')

        thread_id = self._get_active_thread_id(hwnd)
        expected_primary = 0x09 if target_layout == 'en' else 0x0D

        for _ in range(10):  # Wait up to 100ms
            if self._user32.GetForegroundWindow() != hwnd:
                raise RuntimeError('Focus changed while switching keyboard layout')
            current_hkl = self._user32.GetKeyboardLayout(thread_id)
            if current_hkl:
                lang_id = current_hkl & 0xFFFF
                primary_lang = lang_id & 0x03FF
                if primary_lang == expected_primary:
                    return
            time.sleep(0.01)
        raise TimeoutError(f'Windows layout did not switch to {target_layout}')

    def get_per_window_layout_enabled(self):
        enabled = wintypes.BOOL()
        if not self._hook_user32.SystemParametersInfoW(0x104E, 0, ctypes.byref(enabled), 0):
            return None
        return bool(enabled.value)

    def _input_identity(self):
        hwnd = self._user32.GetForegroundWindow()
        info = GUITHREADINFO(cbSize=ctypes.sizeof(GUITHREADINFO))
        if not hwnd or not self._user32.GetGUIThreadInfo(0, ctypes.byref(info)):
            return None, None
        return hwnd, (info.hwndFocus or hwnd, self._focus_generation)

    def _focus_event_callback(self, hook, event, hwnd, object_id, child_id, thread_id, timestamp):
        self._focus_generation += 1

    def get_input_context(self):
        return read_context(self._input_identity, self.get_current_layout)

    def get_current_layout(self):
        hwnd = self._user32.GetForegroundWindow()
        if not hwnd:
            return 'unknown'
        thread_id = self._get_active_thread_id(hwnd)
        hkl = self._user32.GetKeyboardLayout(thread_id)
        if not hkl:
            return 'unknown'
        lang_id = hkl & 0xFFFF
        primary_lang = lang_id & 0x03FF
        if primary_lang == 0x09:
            return 'en'
        if primary_lang == 0x0D:
            return 'he'
        return 'unknown'

    # ----- UI Automation Helpers ---------------------------------------------

    def is_caps_lock_on(self):
        return self._hook_user32.GetKeyState(VK_CAPITAL) & 1 == 1

    def is_password_field_active(self):
        gui_info = GUITHREADINFO(cbSize=ctypes.sizeof(GUITHREADINFO))
        if self._hook_user32.GetGUIThreadInfo(0, ctypes.byref(gui_info)):
            if gui_info.hwndFocus:
                GWL_STYLE = -16
                ES_PASSWORD = 0x0020
                style = self._hook_user32.GetWindowLongW(gui_info.hwndFocus, GWL_STYLE)
                if style & ES_PASSWORD:
                    return True
        return False

    def get_foreground_exe(self):
        hwnd = self._user32.GetForegroundWindow()
        if not hwnd:
            return ''
        pid = wintypes.DWORD()
        self._user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == 0:
            return ''
        h_process = self._kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value
        )
        if not h_process:
            return ''
        try:
            buf = ctypes.create_unicode_buffer(512)
            size = wintypes.DWORD(512)
            success = self._kernel32.QueryFullProcessImageNameW(
                h_process, 0, buf, ctypes.byref(size)
            )
            if success:
                return ntpath.basename(buf.value).lower()
            return ''
        finally:
            self._kernel32.CloseHandle(h_process)

    @staticmethod
    def native_key_to_vk(event):
        """Windows virtual-key code of a Qt key event."""
        return event.nativeVirtualKey()

    # ----- Low-Level Hook Engine ---------------------------------------------

    def _post_quit(self, thread_id, max_retries=10, delay=0.05):
        for _ in range(max_retries):
            if self._hook_user32.PostThreadMessageW(thread_id, WM_QUIT, 0, 0):
                return True
            time.sleep(delay)
        return False

    def _kb_hook_callback(self, n_code, w_param, l_param):
        try:
            if n_code == HC_ACTION:
                kb = ctypes.cast(l_param, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
                if kb.flags & LLKHF_INJECTED:
                    return self._hook_user32.CallNextHookEx(self._hook_id, n_code, w_param, l_param)
                on_key = self._on_key
                if on_key and on_key(kb.vkCode, w_param in (WM_KEYDOWN, WM_SYSKEYDOWN)):
                    return 1
        except Exception:
            logger.error('Error in keyboard hook callback')
        return self._hook_user32.CallNextHookEx(self._hook_id, n_code, w_param, l_param)

    def _hook_thread_func(self):
        self._hook_proc = HOOKPROC(self._kb_hook_callback)
        h_mod = self._kernel32.GetModuleHandleW(None)
        self._hook_id = self._hook_user32.SetWindowsHookExW(WH_KEYBOARD_LL, self._hook_proc, h_mod, 0)
        if not self._hook_id:
            err = ctypes.get_last_error()
            logger.error('Failed to install keyboard hook, error=%d', err)
            return

        logger.info('Keyboard hook installed (id=%s)', self._hook_id)

        self._focus_proc = WINEVENTPROC(self._focus_event_callback)
        focus_hooks = [
            self._hook_user32.SetWinEventHook(event, event, None, self._focus_proc, 0, 0, 0)
            for event in (0x0003, 0x8005)
        ]
        if not all(focus_hooks):
            logger.warning('Focus event tracking unavailable; using direct context checks')

        msg = wintypes.MSG()
        while self._running:
            result = self._hook_user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
            if result <= 0:
                break
            self._hook_user32.TranslateMessage(ctypes.byref(msg))
            self._hook_user32.DispatchMessageW(ctypes.byref(msg))

        for hook in focus_hooks:
            if hook:
                self._hook_user32.UnhookWinEvent(hook)
        self._hook_user32.UnhookWindowsHookEx(self._hook_id)
        self._hook_id = None
        logger.info('Keyboard hook removed')

    def _mouse_hook_callback(self, n_code, w_param, l_param):
        try:
            if n_code == HC_ACTION:
                if w_param in (WM_LBUTTONDOWN, WM_RBUTTONDOWN, WM_XBUTTONDOWN):
                    on_click = self._on_click
                    if on_click:
                        on_click()
        except Exception:
            logger.error('Error in mouse hook callback')
        return self._hook_user32.CallNextHookEx(self._mouse_hook_id, n_code, w_param, l_param)

    def _mouse_thread_func(self):
        self._mouse_hook_proc = HOOKPROC(self._mouse_hook_callback)
        h_mod = self._kernel32.GetModuleHandleW(None)
        self._mouse_hook_id = self._hook_user32.SetWindowsHookExW(
            WH_MOUSE_LL, self._mouse_hook_proc, h_mod, 0
        )
        if not self._mouse_hook_id:
            err = ctypes.get_last_error()
            logger.error('Failed to install mouse hook, error=%d', err)
            return

        logger.info('Mouse hook installed (id=%s)', self._mouse_hook_id)

        msg = wintypes.MSG()
        while self._running:
            result = self._hook_user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
            if result <= 0:
                break
            self._hook_user32.TranslateMessage(ctypes.byref(msg))
            self._hook_user32.DispatchMessageW(ctypes.byref(msg))

        self._hook_user32.UnhookWindowsHookEx(self._mouse_hook_id)
        self._mouse_hook_id = None
        logger.info('Mouse hook removed')

    def start_hooks(self, on_key, on_click):
        if (self._running
                or (self._hook_thread and self._hook_thread.is_alive())
                or (self._mouse_thread and self._mouse_thread.is_alive())):
            raise RuntimeError('Input hooks are already active')
        self._on_key = on_key
        self._on_click = on_click
        self._running = True

        self._hook_thread = threading.Thread(
            target=self._hook_thread_func, daemon=True, name='KeyboardHookThread'
        )
        self._hook_thread.start()

        self._mouse_thread = threading.Thread(
            target=self._mouse_thread_func, daemon=True, name='MouseHookThread'
        )
        self._mouse_thread.start()

    def stop_hooks(self):
        self._running = False
        if self._hook_thread and self._hook_thread.is_alive() and self._hook_thread.ident:
            self._post_quit(self._hook_thread.ident)
        if self._mouse_thread and self._mouse_thread.is_alive() and self._mouse_thread.ident:
            self._post_quit(self._mouse_thread.ident)
        if self._hook_thread and self._hook_thread.is_alive():
            self._hook_thread.join(timeout=2.0)
        if self._mouse_thread and self._mouse_thread.is_alive():
            self._mouse_thread.join(timeout=2.0)
        if self._hook_thread and not self._hook_thread.is_alive():
            self._hook_thread = None
        if self._mouse_thread and not self._mouse_thread.is_alive():
            self._mouse_thread = None
        if self._hook_thread is None and self._mouse_thread is None:
            self._on_key = None
            self._on_click = None
