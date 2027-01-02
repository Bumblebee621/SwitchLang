"""Tests for core.blacklist defaults and loading behavior."""

from unittest import mock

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
