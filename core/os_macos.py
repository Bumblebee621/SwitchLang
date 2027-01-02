"""
os_macos.py — macOS OSBackend stub.

Not implemented yet: implements the full OSBackend interface so main.py reports
"not implemented" instead of crashing at import time.
"""

_TODO = 'macOS support is not implemented yet'


class MacOSBackend:
    """Placeholder OSBackend adapter for macOS."""

    check_context_on_key = False

    def get_per_window_layout_enabled(self):
        return None

    def get_input_context(self):
        return None

    def start_hooks(self, on_key, on_click):
        """Quartz event tap (CGEventTapCreate) for keys and clicks; needs Accessibility permission."""
        raise NotImplementedError(_TODO)

    def stop_hooks(self):
        raise NotImplementedError(_TODO)

    def is_caps_lock_on(self):
        """CGEventSourceFlagsState & kCGEventFlagMaskAlphaShift."""
        raise NotImplementedError(_TODO)

    def is_password_field_active(self):
        """Secure input is on (IsSecureEventInputEnabled)."""
        raise NotImplementedError(_TODO)

    def get_foreground_exe(self):
        raise NotImplementedError(_TODO)

    def get_current_layout(self):
        """TISCopyCurrentKeyboardInputSource -> 'en' / 'he'."""
        raise NotImplementedError(_TODO)

    def toggle_layout(self, target_layout):
        """TISSelectInputSource."""
        raise NotImplementedError(_TODO)

    def send_backspaces(self, count):
        """CGEventPost with kVK_Delete."""
        raise NotImplementedError(_TODO)

    def toggle_caps_lock(self):
        raise NotImplementedError(_TODO)

    def release_shift(self):
        raise NotImplementedError(_TODO)

    def send_vk_key(self, vk, shift=False):
        raise NotImplementedError(_TODO)

    def send_string_as_keys(self, text, layout):
        raise NotImplementedError(_TODO)

    @staticmethod
    def native_key_to_vk(event):
        raise NotImplementedError(_TODO)
