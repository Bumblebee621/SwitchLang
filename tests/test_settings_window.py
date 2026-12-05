"""Tests for SettingsWindow dialog configuration and Escape handling (display-free)."""

from types import SimpleNamespace
from unittest import mock

from PyQt6.QtCore import Qt

from ui.settings_window import SettingsWindow


def test_settings_window_configures_fixed_size_dialog():
    win = SimpleNamespace(
        setWindowTitle=mock.Mock(),
        setFixedSize=mock.Mock(),
        setWindowFlags=mock.Mock(),
    )

    SettingsWindow._configure_window(win)

    win.setFixedSize.assert_called_once()
    w, h = win.setFixedSize.call_args.args
    assert 400 <= w <= 700
    assert 400 <= h <= 800

    flags = win.setWindowFlags.call_args.args[0]
    assert flags & Qt.WindowType.Dialog
    assert flags & Qt.WindowType.WindowCloseButtonHint


def test_escape_closes_settings_when_not_recording():
    win = SimpleNamespace(_recording_keybind=False, close=mock.Mock())
    event = SimpleNamespace(key=lambda: Qt.Key.Key_Escape)

    SettingsWindow.keyPressEvent(win, event)
    win.close.assert_called_once_with()


def test_escape_does_not_close_settings_while_recording_keybind():
    win = SimpleNamespace(
        _recording_keybind=True,
        _suspend_vks=[],
        keybind_btn=mock.Mock(),
        _apply_settings=mock.Mock(),
        clearFocus=mock.Mock(),
        close=mock.Mock(),
    )
    event = SimpleNamespace(
        key=lambda: Qt.Key.Key_Escape,
        modifiers=lambda: Qt.KeyboardModifier.NoModifier,
    )

    with mock.patch('ui.settings_window.osapi.native_key_to_vk', return_value=0x1B):
        SettingsWindow.keyPressEvent(win, event)

    win.close.assert_not_called()
    assert win._recording_keybind is False
    assert win._suspend_vks == [0x1B]
