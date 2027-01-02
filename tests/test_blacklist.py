"""Tests for core.blacklist defaults, loading, persistence, and IDE detection."""

import json
from unittest import mock

import pytest

from core.blacklist import (
    BlacklistManager,
    CONSOLE_EXECUTABLES,
    DEFAULT_BLACKLIST,
    IDE_EXECUTABLES,
)


def test_default_blacklist_includes_consoles_and_ides():
    assert CONSOLE_EXECUTABLES <= DEFAULT_BLACKLIST
    assert IDE_EXECUTABLES <= DEFAULT_BLACKLIST
    for exe in ('wezterm-gui', 'wezterm-gui.exe', 'windowsterminal.exe', 'alacritty', 'code', 'code.exe', 'pycharm64.exe'):
        assert exe in DEFAULT_BLACKLIST


def test_blacklist_entries_are_lowercase_and_linux_comm_sized():
    for exe in DEFAULT_BLACKLIST:
        assert exe == exe.lower()
        if not exe.endswith('.exe'):
            assert len(exe) <= 15, f'{exe!r} exceeds 15-char /proc/<pid>/comm limit'


def test_manager_loads_defaults_when_config_missing(tmp_path):
    fake_os = mock.Mock()
    mgr = BlacklistManager(str(tmp_path / 'config.json'), os_backend=fake_os)
    fake_os.get_foreground_exe.return_value = 'wezterm-gui'
    assert mgr.is_blacklisted() is True
    fake_os.get_foreground_exe.return_value = 'pycharm'
    assert mgr.is_blacklisted() is True
    fake_os.get_foreground_exe.return_value = 'firefox'
    assert mgr.is_blacklisted() is False


def test_manager_caches_lazy_os_backend_across_queries(tmp_path):
    fake_os = mock.Mock()
    fake_os.get_foreground_exe.return_value = 'firefox'
    mgr = BlacklistManager(str(tmp_path / 'config.json'))
    with mock.patch('core.blacklist.osapi.create_os_backend', return_value=fake_os) as factory:
        assert mgr.get_foreground_exe() == 'firefox'
        assert mgr.get_foreground_exe() == 'firefox'
    factory.assert_called_once_with()


@pytest.mark.parametrize('exe_name', ['code', 'Code.EXE', 'PYCHARM64.EXE', 'NVIM.EXE', 'nvim-qt'])
def test_is_ide_editor_matches_builtin_ide_executables_case_insensitively(tmp_path, exe_name):
    mgr = BlacklistManager(str(tmp_path / 'config.json'), os_backend=mock.Mock())

    assert mgr.is_ide_editor(exe_name) is True


def test_is_ide_editor_matches_custom_tech_apps_and_falls_back_to_foreground(tmp_path):
    fake_os = mock.Mock()
    fake_os.get_foreground_exe.return_value = 'MyCustomIDE.exe'
    mgr = BlacklistManager(str(tmp_path / 'config.json'), os_backend=fake_os)
    mgr.add_tech_app('MyCustomIDE.EXE')

    assert mgr.is_ide_editor('mycustomide.exe') is True
    assert mgr.is_ide_editor('MYCUSTOMIDE.EXE') is True
    assert mgr.is_ide_editor() is True
    assert mgr.is_ide_editor('firefox') is False


def test_add_remove_and_get_list_persist_sorted_lowercase(tmp_path):
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps({'blacklist': ['Zebra.exe', 'alpha.exe']}), encoding='utf-8')
    mgr = BlacklistManager(str(config_path), os_backend=mock.Mock())

    assert mgr.get_list() == ['alpha.exe', 'zebra.exe']

    mgr.add('Middle.exe')
    assert mgr.get_list() == ['alpha.exe', 'middle.exe', 'zebra.exe']

    mgr.remove('ALPHA.EXE')
    mgr.remove('not-present.exe')
    assert mgr.get_list() == ['middle.exe', 'zebra.exe']

    saved = json.loads(config_path.read_text(encoding='utf-8'))
    assert saved['blacklist'] == ['middle.exe', 'zebra.exe']


def test_add_remove_and_get_tech_apps_list_persist_sorted_lowercase(tmp_path):
    config_path = tmp_path / 'config.json'
    mgr = BlacklistManager(str(config_path), os_backend=mock.Mock())

    mgr.add_tech_app('Slack.exe')
    mgr.add_tech_app('Discord')
    mgr.add_tech_app('discord')
    assert mgr.get_tech_apps_list() == ['discord', 'slack.exe']

    mgr.remove_tech_app('SLACK.EXE')
    mgr.remove_tech_app('missing')
    assert mgr.get_tech_apps_list() == ['discord']

    saved = json.loads(config_path.read_text(encoding='utf-8'))
    assert saved['tech_apps'] == ['discord']


@pytest.mark.parametrize(
    'raw_content',
    [
        '{not valid json',
        '["list-not-dict"]',
        '42',
    ],
)
def test_corrupt_config_recovers_to_default_blacklist_and_empty_tech_apps(tmp_path, raw_content):
    config_path = tmp_path / 'config.json'
    config_path.write_text(raw_content, encoding='utf-8')

    mgr = BlacklistManager(str(config_path), os_backend=mock.Mock())

    assert set(mgr.get_list()) == DEFAULT_BLACKLIST
    assert mgr.get_tech_apps_list() == []


def test_save_preserves_unrelated_config_keys(tmp_path):
    config_path = tmp_path / 'config.json'
    config_path.write_text(
        json.dumps({
            'model_mode': 'smart',
            'sensitivity': 5.5,
            'blacklist': ['alpha.exe'],
            'custom_nested': {'enabled': True},
        }),
        encoding='utf-8',
    )
    mgr = BlacklistManager(str(config_path), os_backend=mock.Mock())

    mgr.add('beta.exe')
    mgr.add_tech_app('mytool')

    saved = json.loads(config_path.read_text(encoding='utf-8'))
    assert saved['model_mode'] == 'smart'
    assert saved['sensitivity'] == 5.5
    assert saved['custom_nested'] == {'enabled': True}
    assert saved['blacklist'] == ['alpha.exe', 'beta.exe']
    assert saved['tech_apps'] == ['mytool']


def test_utf8_bom_config_loads_and_preserves_unrelated_keys_on_save(tmp_path):
    config_path = tmp_path / 'config.json'
    config_path.write_text(
        json.dumps({'baseline_delta': 7.5, 'blacklist': ['alpha.exe'], 'tech_apps': ['vim']}),
        encoding='utf-8-sig',
    )

    mgr = BlacklistManager(str(config_path), os_backend=mock.Mock())
    assert mgr.get_list() == ['alpha.exe']
    assert mgr.get_tech_apps_list() == ['vim']

    mgr.add('beta.exe')
    saved = json.loads(config_path.read_text(encoding='utf-8'))
    assert saved['baseline_delta'] == 7.5
    assert saved['blacklist'] == ['alpha.exe', 'beta.exe']
