"""Tests for SettingsWindow dialog configuration, state sync, and helper functions."""

import json
import os
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtGui import QKeyEvent

import main
from core.blacklist import BlacklistManager
from ui.settings_window import (
    VK_CONTROL,
    VK_MENU,
    VK_SHIFT,
    DownloadWorker,
    SettingsWindow,
    vk_list_to_label,
    vk_name,
)
from ui.tray import SystemTrayApp


@pytest.fixture
def make_settings_window(qapp, tmp_path):
    created = []
    fake_os = SimpleNamespace(get_foreground_exe=lambda: '')

    with mock.patch('ui.settings_window.is_startup_enabled', return_value=False):
        def _make(config_data=None, blacklist_manager=None):
            cfg_path = tmp_path / 'config.json'
            if config_data is not None:
                raw = config_data if isinstance(config_data, str) else json.dumps(config_data)
                cfg_path.write_text(raw, encoding='utf-8')
            bl = blacklist_manager or BlacklistManager(str(cfg_path), os_backend=fake_os)
            win = SettingsWindow(str(cfg_path), bl, '')
            created.append(win)
            return win, cfg_path, bl

        yield _make

    for win in created:
        if win._fg_timer is not None:
            win._fg_timer.stop()
        win.hide()
        win.deleteLater()


@pytest.mark.parametrize(
    ('vk', 'expected'),
    [
        (0x41, 'A'),
        (0x5A, 'Z'),
        (0x30, '0'),
        (0x39, '9'),
        (0x70, 'F1'),
        (0x7B, 'F12'),
        (0x60, 'Num0'),
        (0x69, 'Num9'),
        (0x1B, 'Esc'),
        (0x20, 'Space'),
        (0x99, '0x99'),
    ],
)
def test_vk_name(vk, expected):
    assert vk_name(vk) == expected


@pytest.mark.parametrize(
    ('vk_list', 'expected'),
    [
        ([], 'Not set'),
        ([0x7B], 'F12'),
        ([0x41, VK_MENU, VK_SHIFT, VK_CONTROL], 'Ctrl + Shift + Alt + A'),
        ([0x7B, 0x41, VK_CONTROL], 'Ctrl + A + F12'),
    ],
)
def test_vk_list_to_label(vk_list, expected):
    assert vk_list_to_label(vk_list) == expected


def test_settings_window_configures_fixed_size_dialog(make_settings_window):
    win, _, _ = make_settings_window()

    assert win.minimumSize() == win.maximumSize()
    assert 400 <= win.width() <= 700
    assert 400 <= win.height() <= 800
    flags = win.windowFlags()
    assert flags & Qt.WindowType.Dialog
    assert flags & Qt.WindowType.WindowCloseButtonHint


def test_escape_closes_settings_when_not_recording(make_settings_window):
    win, _, _ = make_settings_window()
    win.show()
    assert win.isVisible() is True

    event = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
    win.keyPressEvent(event)

    assert win.isVisible() is False
    assert win._fg_timer.isActive() is False


def test_escape_does_not_close_settings_while_recording_keybind(make_settings_window):
    win, _, _ = make_settings_window()
    win.show()
    win._start_keybind_recording()

    event = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
    with mock.patch('ui.settings_window.osapi.native_key_to_vk', return_value=0x1B):
        win.keyPressEvent(event)

    assert win.isVisible() is True
    assert win._recording_keybind is False
    assert win._suspend_vks == [0x1B]
    assert win.keybind_btn.text() == 'Esc'


@pytest.mark.parametrize(
    ('platform', 'raw_input', 'expected'),
    [
        ('win32', 'notepad', 'notepad.exe'),
        ('win32', '  Code.EXE  ', 'Code.EXE'),
        ('linux', 'firefox', 'firefox'),
        ('linux', '  kitty  ', 'kitty'),
    ],
)
def test_add_app_handles_platform_exe_suffix(make_settings_window, platform, raw_input, expected):
    win, _, _ = make_settings_window()
    win.exe_input.setText(raw_input)
    add_fn = mock.Mock()
    refresh_fn = mock.Mock()

    with mock.patch('ui.settings_window.sys.platform', platform):
        win._add_app(win.exe_input, add_fn, refresh_fn)

    add_fn.assert_called_once_with(expected)
    refresh_fn.assert_called_once_with()
    assert win.exe_input.text() == ''


def test_add_app_ignores_whitespace_only_input(make_settings_window):
    win, _, _ = make_settings_window()
    win.exe_input.setText('   ')
    add_fn = mock.Mock()
    refresh_fn = mock.Mock()

    win._add_app(win.exe_input, add_fn, refresh_fn)

    add_fn.assert_not_called()
    refresh_fn.assert_not_called()


def test_load_config_does_not_write_or_wipe_suspend_keybind(make_settings_window):
    initial = {
        'enabled': True,
        'debug_mode': False,
        'baseline_delta': 6.0,
        'model_mode': 'technical',
        'suspend_keybind_vks': [17, 123],
        'suspend_duration_sec': 60,
        'suspend_switch_layout': False,
    }
    win, cfg_path, _ = make_settings_window(config_data=initial)

    assert win.keybind_btn.text() == 'Ctrl + F12'
    assert win.delta_label.text() == '\u0394 = 6.0'
    assert win.model_tech_radio.isChecked() is True
    assert json.loads(cfg_path.read_text(encoding='utf-8')) == initial


def test_download_worker_emits_error_on_false_return_and_closes_dialog(qapp, make_settings_window):
    errors = []
    worker = DownloadWorker('https://example.com/bad')
    worker.error.connect(errors.append)

    with mock.patch('ui.settings_window.download_and_install', return_value=False):
        worker.run()
    assert len(errors) == 1

    win, _, _ = make_settings_window()

    with mock.patch('ui.settings_window.download_and_install', side_effect=RuntimeError('network down')), \
            mock.patch('ui.settings_window.QMessageBox.critical') as critical_mock:
        win._start_download('https://example.com/bad')
        assert win._download_worker.wait(2000)
        qapp.processEvents()

    assert win._progress_dialog.isVisible() is False
    critical_mock.assert_called_once()
    assert 'network down' in critical_mock.call_args.args[2]


def test_tray_toggle_syncs_settings_window_and_persists_across_other_edits(make_settings_window):
    win, cfg_path, _ = make_settings_window(config_data={'enabled': True, 'baseline_delta': 6.0})

    hm = SimpleNamespace(enabled=True, _suspend_duration=60, correction_status='')
    hm.set_enabled = lambda v: setattr(hm, 'enabled', v)
    hm.apply_config = lambda d: setattr(hm, 'enabled', d.get('enabled', True))

    tray = SystemTrayApp(win, hm, '')
    tray._status_timer.stop()
    try:
        win.settings_changed.connect(lambda d: (hm.apply_config(d), tray.update_from_settings(d)))

        with mock.patch.object(tray, 'showMessage'):
            tray._toggle_engine()

        assert hm.enabled is False
        assert win.enable_check.isChecked() is False
        assert json.loads(cfg_path.read_text(encoding='utf-8'))['enabled'] is False

        win.sensitivity_slider.setValue(50)

        assert hm.enabled is False
        assert tray.toggle_action.text() == 'Enable'
        assert json.loads(cfg_path.read_text(encoding='utf-8'))['enabled'] is False
        assert json.loads(cfg_path.read_text(encoding='utf-8'))['baseline_delta'] == 5.0
    finally:
        tray.hide()
        tray.deleteLater()


def test_update_foreground_apps_ignores_linux_self_process_names(make_settings_window):
    win, _, bl = make_settings_window()

    self_exe = os.path.basename(sys.executable).lower()
    with mock.patch.object(
        bl,
        'get_foreground_exe',
        side_effect=['firefox', 'python', 'python3', 'switchlang', self_exe],
    ):
        for _ in range(5):
            win._update_foreground_apps()

    assert win.capture_btn.text() == 'Blacklist latest foreground App: firefox'
    assert win.tech_capture_btn.text() == 'Add latest foreground App: firefox'


@pytest.mark.parametrize('raw_json', ['[]', 'null', '"hello"', '42'])
def test_non_dict_config_json_falls_back_safely(make_settings_window, tmp_path, raw_json):
    cfg_path = tmp_path / 'config.json'
    cfg_path.write_text(raw_json, encoding='utf-8')

    with mock.patch.object(main, 'CONFIG_PATH', str(cfg_path)):
        assert main.load_config() == {}

    bl = BlacklistManager(str(cfg_path), os_backend=SimpleNamespace(get_foreground_exe=lambda: ''))
    assert bl.blacklisted
    assert bl.tech_apps == set()

    win, _, _ = make_settings_window(blacklist_manager=bl)

    assert win.enable_check.isChecked() is True
    win.sensitivity_slider.setValue(45)
    saved = json.loads(cfg_path.read_text(encoding='utf-8'))
    assert isinstance(saved, dict)
    assert saved['baseline_delta'] == 4.5

    # Also verify BlacklistManager.save() recovers when config.json is non-dict
    cfg_path.write_text(raw_json, encoding='utf-8')
    bl.add('custom-app')
    saved_bl = json.loads(cfg_path.read_text(encoding='utf-8'))
    assert isinstance(saved_bl, dict)
    assert 'custom-app' in saved_bl['blacklist']


def test_failed_startup_toggle_reverts_checkbox_and_clear_keybind_stops_recording(make_settings_window):
    win, _, _ = make_settings_window()

    with mock.patch('ui.settings_window.set_startup_enabled', return_value=False) as set_startup:
        win.startup_check.setChecked(True)
    assert win.startup_check.isChecked() is False
    set_startup.assert_called_once_with(True)

    win._start_keybind_recording()
    assert win._recording_keybind is True
    win._clear_keybind()
    assert win._recording_keybind is False
    assert win.keybind_btn.text() == 'Not set'
