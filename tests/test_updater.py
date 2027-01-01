"""Unit tests for core.updater release selection and download error reporting."""

import io
import json
from unittest import mock

import pytest

from core import updater


def _mock_urlopen_payload(payload):
    resp = mock.MagicMock()
    resp.__enter__.return_value = io.BytesIO(json.dumps(payload).encode('utf-8'))
    return resp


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


def test_download_and_install_raises_on_error():
    with mock.patch('urllib.request.urlopen', side_effect=OSError('network down')):
        with pytest.raises(OSError, match='network down'):
            updater.download_and_install('https://example.com/SwitchLang_Setup.exe')
