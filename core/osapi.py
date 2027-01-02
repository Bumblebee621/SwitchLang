"""
osapi.py — Platform OSBackend seam, InputContext value type, and backend factory.

Every OS adapter (core/os_windows.py, core/os_linux.py, core/os_macos.py)
implements OSBackend as an instantiable class with no import-time native FFI.
"""

from dataclasses import dataclass
import sys
from typing import Callable, Protocol, runtime_checkable


@dataclass(frozen=True)
class InputContext:
    """A window/control identity and the keyboard layout observed with it."""
    window: object
    focus: object
    layout: str

    @property
    def identity(self):
        return self.window, self.focus


def read_context(get_identity, get_layout):
    """Reject a layout sample if focus moved while the query was in flight."""
    try:
        window, focus = get_identity()
        layout = get_layout()
        if not window or (window, focus) != get_identity():
            return None
        return InputContext(window, focus, layout)
    except Exception:
        return None


@runtime_checkable
class OSBackend(Protocol):
    """Platform seam implemented by LinuxOSBackend, WindowsOSBackend, and MacOSBackend."""

    check_context_on_key: bool

    def get_per_window_layout_enabled(self) -> bool | None: ...
    def get_input_context(self) -> InputContext | None: ...
    def start_hooks(self, on_key: Callable[[int, bool], bool], on_click: Callable[[], None]) -> None: ...
    def stop_hooks(self) -> None: ...
    def is_caps_lock_on(self) -> bool: ...
    def is_password_field_active(self) -> bool: ...
    def get_foreground_exe(self) -> str: ...
    def get_current_layout(self) -> str: ...
    def toggle_layout(self, target_layout: str) -> None: ...
    def send_backspaces(self, count: int) -> None: ...
    def toggle_caps_lock(self) -> None: ...
    def release_shift(self) -> None: ...
    def send_vk_key(self, vk: int, shift: bool = False) -> None: ...
    def send_string_as_keys(self, text: str, layout: str) -> None: ...
    def native_key_to_vk(self, event) -> int: ...


_UNSET = object()


def create_os_backend(desktop=_UNSET) -> OSBackend:
    """Instantiate the OSBackend adapter for the current platform."""
    if sys.platform == 'win32':
        from core.os_windows import WindowsOSBackend
        return WindowsOSBackend()
    if sys.platform == 'darwin':
        from core.os_macos import MacOSBackend
        return MacOSBackend()
    from core.os_linux import LinuxOSBackend
    if desktop is _UNSET:
        return LinuxOSBackend()
    return LinuxOSBackend(desktop=desktop)


def native_key_to_vk(event) -> int:
    """Map a Qt key event to a SwitchLang virtual-key code without an active backend."""
    if sys.platform == 'win32':
        from core.os_windows import WindowsOSBackend
        return WindowsOSBackend.native_key_to_vk(event)
    if sys.platform == 'darwin':
        from core.os_macos import MacOSBackend
        return MacOSBackend.native_key_to_vk(event)
    from core.os_linux import LinuxOSBackend
    return LinuxOSBackend.native_key_to_vk(event)
