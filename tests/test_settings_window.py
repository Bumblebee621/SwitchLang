"""Tests for SettingsWindow dialog configuration, state sync, and error handling."""

import json
import os
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

import main
from core.blacklist import BlacklistManager
from ui.settings_window import DownloadWorker, SettingsWindow
from ui.tray import SystemTrayApp


_QAPP = None


@pytest.fixture(scope='session')
def qapp():
    global _QAPP
    if not os.environ.get('QT_QPA_PLATFORM'):
        os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    _QAPP = QApplication.instance() or QApplication([])
    return _QAPP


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


def test_load_config_does_not_write_or_wipe_suspend_keybind(qapp, tmp_path):
    cfg_path = tmp_path / 'config.json'
    initial = {
        'enabled': True,
        'debug_mode': False,
        'baseline_delta': 6.0,
        'model_mode': 'technical',
        'suspend_keybind_vks': [17, 123],
        'suspend_duration_sec': 60,
        'suspend_switch_layout': False,
    }
    cfg_path.write_text(json.dumps(initial), encoding='utf-8')

    with mock.patch('ui.settings_window.is_startup_enabled', return_value=False):
        win = SettingsWindow(str(cfg_path), BlacklistManager(str(cfg_path)), '')

    assert win.keybind_btn.text() == 'Ctrl + F12'
    assert win.delta_label.text() == '\u0394 = 6.0'
    assert win.model_tech_radio.isChecked() is True
    assert json.loads(cfg_path.read_text(encoding='utf-8')) == initial


def test_download_worker_emits_error_on_false_return_and_closes_dialog(qapp, tmp_path):
    errors = []
    worker = DownloadWorker('https://example.com/bad')
    worker.error.connect(errors.append)

    with mock.patch('ui.settings_window.download_and_install', return_value=False):
        worker.run()
    assert len(errors) == 1

    cfg_path = tmp_path / 'config.json'
    with mock.patch('ui.settings_window.is_startup_enabled', return_value=False):
        win = SettingsWindow(str(cfg_path), BlacklistManager(str(cfg_path)), '')

    with mock.patch('ui.settings_window.download_and_install', side_effect=RuntimeError('network down')), \
            mock.patch('ui.settings_window.QMessageBox.critical') as critical_mock:
        win._start_download('https://example.com/bad')
        assert win._download_worker.wait(2000)
        qapp.processEvents()

    assert win._progress_dialog.isVisible() is False
    critical_mock.assert_called_once()
    assert 'network down' in critical_mock.call_args.args[2]


def test_tray_toggle_syncs_settings_window_and_persists_across_other_edits(qapp, tmp_path):
    cfg_path = tmp_path / 'config.json'
    cfg_path.write_text(json.dumps({'enabled': True, 'baseline_delta': 6.0}), encoding='utf-8')

    with mock.patch('ui.settings_window.is_startup_enabled', return_value=False):
        win = SettingsWindow(str(cfg_path), BlacklistManager(str(cfg_path)), '')

    hm = SimpleNamespace(enabled=True, _suspend_duration=60, correction_status='')
    hm.set_enabled = lambda v: setattr(hm, 'enabled', v)
    hm.apply_config = lambda d: setattr(hm, 'enabled', d.get('enabled', True))

    tray = SystemTrayApp(win, hm, '')
    tray._status_timer.stop()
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


def test_update_foreground_apps_ignores_linux_self_process_names(qapp, tmp_path):
    cfg_path = tmp_path / 'config.json'
    bl = BlacklistManager(str(cfg_path))
    with mock.patch('ui.settings_window.is_startup_enabled', return_value=False):
        win = SettingsWindow(str(cfg_path), bl, '')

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
def test_non_dict_config_json_falls_back_safely(qapp, tmp_path, raw_json):
    cfg_path = tmp_path / 'config.json'
    cfg_path.write_text(raw_json, encoding='utf-8')

    with mock.patch.object(main, 'CONFIG_PATH', str(cfg_path)):
        assert main.load_config() == {}

    bl = BlacklistManager(str(cfg_path))
    assert bl.blacklisted
    assert bl.tech_apps == set()

    with mock.patch('ui.settings_window.is_startup_enabled', return_value=False):
        win = SettingsWindow(str(cfg_path), bl, '')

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


def test_failed_startup_toggle_reverts_checkbox_and_clear_keybind_stops_recording(qapp, tmp_path):
    cfg_path = tmp_path / 'config.json'
    with mock.patch('ui.settings_window.is_startup_enabled', return_value=False):
        win = SettingsWindow(str(cfg_path), BlacklistManager(str(cfg_path)), '')

    with mock.patch('ui.settings_window.set_startup_enabled', return_value=False) as set_startup:
        win.startup_check.setChecked(True)
    assert win.startup_check.isChecked() is False
    set_startup.assert_called_once_with(True)

    win._start_keybind_recording()
    assert win._recording_keybind is True
    win._clear_keybind()
    assert win._recording_keybind is False
    assert win.keybind_btn.text() == 'Not set'
