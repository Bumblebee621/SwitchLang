"""Unit tests for core.updater version comparison, release selection, and downloads."""

import io
import json
from unittest import mock

import pytest

from core import updater


def _mock_urlopen_payload(payload):
    resp = mock.MagicMock()
    resp.__enter__.return_value = io.BytesIO(json.dumps(payload).encode('utf-8'))
    return resp


def _mock_urlopen_chunks(chunks, content_length=None):
    stream = mock.MagicMock()
    stream.read.side_effect = list(chunks) + [b'']
    stream.getheader.return_value = content_length
    resp = mock.MagicMock()
    resp.__enter__.return_value = stream
    return resp


@pytest.mark.parametrize(
    ('latest', 'current', 'expected'),
    [
        ('1.2.3', '1.2.3', False),
        ('1.2.2', '1.2.3', False),
        ('1.2.4', '1.2.3', True),
        ('1.2', '1.2.1', False),
        ('1.2.1', '1.2', True),
        ('1.2', '1.2.0', False),
        ('2', '1.9.9', True),
        ('1.2.0-rc1', '1.1.0', False),
        ('not-a-version', '1.0.0', False),
        ('', '1.0.0', False),
        (None, '1.0.0', False),
    ],
)
def test_is_version_higher(latest, current, expected):
    assert updater._is_version_higher(latest, current) is expected


def test_check_for_updates_short_circuits_on_non_windows():
    with mock.patch.object(updater.sys, 'platform', 'linux'), \
            mock.patch('urllib.request.urlopen') as urlopen_mock:
        assert updater.check_for_updates() == (None, None)

    urlopen_mock.assert_not_called()


def test_check_for_updates_returns_none_when_tag_name_missing():
    payload = {'assets': [{'name': 'SwitchLang_Setup.exe', 'browser_download_url': 'https://example.com/a.exe'}]}
    with mock.patch.object(updater.sys, 'platform', 'win32'), \
            mock.patch('urllib.request.urlopen', return_value=_mock_urlopen_payload(payload)):
        assert updater.check_for_updates() == (None, None)


def test_check_for_updates_returns_none_on_network_error():
    with mock.patch.object(updater.sys, 'platform', 'win32'), \
            mock.patch('urllib.request.urlopen', side_effect=OSError('offline')):
        assert updater.check_for_updates() == (None, None)


def test_check_for_updates_rejects_non_exe_assets():
    payload = {
        'tag_name': 'v9.9.9',
        'assets': [
            {'name': 'SHA256SUMS.txt', 'browser_download_url': 'https://example.com/SHA256SUMS.txt'},
            {'name': 'switchlang-linux.tar.gz', 'browser_download_url': 'https://example.com/switchlang-linux.tar.gz'},
        ],
    }
    with mock.patch.object(updater.sys, 'platform', 'win32'), \
            mock.patch('urllib.request.urlopen', return_value=_mock_urlopen_payload(payload)):
        assert updater.check_for_updates() == (None, None)


def test_check_for_updates_prefers_named_setup_exe_then_exe_fallback():
    named_payload = {
        'tag_name': 'v9.9.9',
        'assets': [
            {'name': 'other.exe', 'browser_download_url': 'https://example.com/other.exe'},
            {'name': 'SwitchLang_Setup.exe', 'browser_download_url': 'https://example.com/SwitchLang_Setup.exe'},
        ],
    }
    with mock.patch.object(updater.sys, 'platform', 'win32'), \
            mock.patch('urllib.request.urlopen', return_value=_mock_urlopen_payload(named_payload)):
        assert updater.check_for_updates() == ('9.9.9', 'https://example.com/SwitchLang_Setup.exe')

    fallback_payload = {
        'tag_name': 'v9.9.9',
        'assets': [
            {'name': 'SHA256SUMS.txt', 'browser_download_url': 'https://example.com/SHA256SUMS.txt'},
            {'name': 'SwitchLang-9.9.9-Setup.exe', 'browser_download_url': 'https://example.com/SwitchLang-9.9.9-Setup.exe'},
        ],
    }
    with mock.patch.object(updater.sys, 'platform', 'win32'), \
            mock.patch('urllib.request.urlopen', return_value=_mock_urlopen_payload(fallback_payload)):
        assert updater.check_for_updates() == ('9.9.9', 'https://example.com/SwitchLang-9.9.9-Setup.exe')


@pytest.mark.parametrize(
    ('content_length', 'expected_total'),
    [
        ('8', 8),
        (None, 0),
    ],
)
def test_download_and_install_writes_chunks_reports_progress_and_launches_installer(
    tmp_path,
    content_length,
    expected_total,
):
    progress = []
    expected_path = str(tmp_path / 'SwitchLang_Setup.exe')

    with mock.patch('urllib.request.urlopen', return_value=_mock_urlopen_chunks([b'abc', b'defgh'], content_length)), \
            mock.patch('tempfile.gettempdir', return_value=str(tmp_path)), \
            mock.patch('subprocess.Popen') as popen_mock, \
            mock.patch('time.sleep') as sleep_mock, \
            mock.patch('os._exit') as exit_mock:
        updater.download_and_install(
            'https://example.com/SwitchLang_Setup.exe',
            progress_callback=lambda cur, total: progress.append((cur, total)),
        )

    assert (tmp_path / 'SwitchLang_Setup.exe').read_bytes() == b'abcdefgh'
    assert progress == [(3, expected_total), (8, expected_total)]
    popen_mock.assert_called_once_with([expected_path, '/SILENT'])
    sleep_mock.assert_called_once_with(1)
    exit_mock.assert_called_once_with(0)


def test_download_and_install_raises_on_error():
    with mock.patch('urllib.request.urlopen', side_effect=OSError('network down')):
        with pytest.raises(OSError, match='network down'):
            updater.download_and_install('https://example.com/SwitchLang_Setup.exe')
