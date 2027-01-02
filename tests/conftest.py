"""Shared pytest fixtures for SwitchLang tests."""

import os

import pytest


@pytest.fixture(scope='session')
def qapp():
    """Return an offscreen QApplication instance without leaking QT_QPA_PLATFORM."""
    previous = os.environ.get('QT_QPA_PLATFORM')
    changed = False
    if not previous:
        os.environ['QT_QPA_PLATFORM'] = 'offscreen'
        changed = True

    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    try:
        yield app
    finally:
        if changed:
            os.environ.pop('QT_QPA_PLATFORM', None)
