"""
settings_window.py — Main settings dialog with General and Blacklist tabs.
"""

import json
import os
import sys
from PyQt6.QtWidgets import (
    QMainWindow, QTabWidget, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QCheckBox, QSlider, QPushButton, QLineEdit,
    QListWidget, QGroupBox, QFrame, QSizePolicy, QMessageBox,
    QScrollArea, QSpinBox, QProgressDialog, QRadioButton
)
from PyQt6.QtCore import Qt, pyqtSignal, QTimer, QThread
from PyQt6.QtGui import QFont, QIcon, QKeyEvent

from core import osapi
from core.startup import is_startup_enabled, is_startup_managed, set_startup_enabled
from core.updater import check_for_updates, download_and_install

VK_CONTROL = 0x11
VK_SHIFT = 0x10
VK_MENU = 0x12  # Alt

VK_SPECIAL = {
    0x08: 'Backspace', 0x09: 'Tab', 0x0D: 'Enter', 0x1B: 'Esc',
    0x20: 'Space', 0x21: 'PgUp', 0x22: 'PgDn', 0x23: 'End', 0x24: 'Home',
    0x25: 'Left', 0x26: 'Up', 0x27: 'Right', 0x28: 'Down',
    0x2D: 'Insert', 0x2E: 'Delete', 0xFF: 'Fn',
    0xBA: ';', 0xBB: '=', 0xBC: ',', 0xBD: '-', 0xBE: '.', 0xBF: '/',
    0xC0: '`', 0xDB: '[', 0xDC: '\\', 0xDD: ']', 0xDE: "'",
    0x6A: 'Num*', 0x6B: 'Num+', 0x6D: 'Num-', 0x6E: 'Num.', 0x6F: 'Num/',
}


def vk_name(vk):
    if 0x41 <= vk <= 0x5A or 0x30 <= vk <= 0x39:
        return chr(vk)
    if 0x70 <= vk <= 0x7B:
        return f'F{vk - 0x6F}'
    if 0x60 <= vk <= 0x69:
        return f'Num{vk - 0x60}'
    return VK_SPECIAL.get(vk, f'0x{vk:02X}')


def vk_list_to_label(vk_list):
    """Convert a list of VK codes to a human-readable label like 'Ctrl+F12'."""
    if not vk_list:
        return 'Not set'
    parts = []
    remaining = set(vk_list)
    for vk, name in [(VK_CONTROL, 'Ctrl'), (VK_SHIFT, 'Shift'), (VK_MENU, 'Alt')]:
        if vk in remaining:
            parts.append(name)
            remaining.discard(vk)
    for vk in sorted(remaining):
        parts.append(vk_name(vk))
    return ' + '.join(parts)


class UpdateWorker(QThread):
    """Worker thread to check for updates without freezing UI."""
    finished = pyqtSignal(str, str)  # version, url

    def run(self):
        v, url = check_for_updates()
        self.finished.emit(v or "", url or "")


class DownloadWorker(QThread):
    """Worker thread to download and install updates."""
    progress = pyqtSignal(int, int)
    error = pyqtSignal(str)

    def __init__(self, url):
        super().__init__()
        self.url = url

    def run(self):
        try:
            ok = download_and_install(self.url, progress_callback=self.progress.emit)
            if ok is False:
                self.error.emit("Download failed.")
        except Exception as e:
            self.error.emit(str(e))



class SettingsWindow(QMainWindow):
    """Settings window accessible from the system tray."""

    settings_changed = pyqtSignal(dict)

    def __init__(self, config_path, blacklist_manager, icon_path, version="1.0.0", parent=None):
        super().__init__(parent)
        self.config_path = config_path
        self.blacklist_manager = blacklist_manager
        self.version = version

        if icon_path and os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))

        # Guard: timer is created inside _build_blacklist_tab; initialise
        # to None here so closeEvent is safe even if construction fails.
        self._fg_timer = None
        self._loading_config = False

        self._configure_window()
        self._build_ui()
        self._load_config()

    def _configure_window(self):
        """Configure fixed-size dialog hints so tiling WMs float the window centered."""
        self.setWindowTitle('SwitchLang — Settings')
        self.setFixedSize(540, 620)
        self.setWindowFlags(
            Qt.WindowType.Dialog
            | Qt.WindowType.WindowCloseButtonHint
        )

    def _build_ui(self):
        """Build the full UI layout."""
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(12)

        title = QLabel('SwitchLang')
        title.setObjectName('title_label')
        layout.addWidget(title)

        subtitle = QLabel(
            'Real-time keyboard layout auto-switcher for '
            'English \u2194 Hebrew'
        )
        subtitle.setObjectName('subtitle_label')
        layout.addWidget(subtitle)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet('background-color: #45475a; max-height: 1px;')
        layout.addWidget(sep)

        self._fg_timer = QTimer(self)
        self._fg_timer.setInterval(1000)

        tabs = QTabWidget()
        tabs.addTab(self._build_general_tab(), 'General')
        tabs.addTab(self._build_language_model_tab(), 'Language Model')
        tabs.addTab(self._build_blacklist_tab(), 'Blacklist')
        tabs.addTab(self._build_about_tab(), 'About')
        layout.addWidget(tabs)

        self._fg_timer.timeout.connect(self._update_foreground_apps)


    def _build_general_tab(self):
        """Build the General settings tab with scrolling support."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        # Ensure the scroll area doesn't have a background that clashes
        scroll.setStyleSheet('QScrollArea, #general_tab_container { background: transparent; }')

        container = QWidget()
        container.setObjectName('general_tab_container')
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)

        enable_group = QGroupBox('Engine Control')
        eg_layout = QVBoxLayout(enable_group)

        self.enable_check = QCheckBox('Enable auto-switching')
        self.enable_check.setFont(QFont('Segoe UI', 13))
        eg_layout.addWidget(self.enable_check)

        self.status_label = QLabel('Active')
        self.status_label.setObjectName('status_active')
        self.enable_check.toggled.connect(self._update_status_label)
        self.enable_check.toggled.connect(self._apply_settings)
        eg_layout.addWidget(self.status_label)

        self.startup_check = QCheckBox('Launch SwitchLang on startup')
        self.startup_check.setFont(QFont('Segoe UI', 11))
        self.startup_check.setChecked(is_startup_enabled())
        if is_startup_managed():
            self.startup_check.setEnabled(False)
            self.startup_check.setToolTip('Managed by services.switchlang.autostart in your NixOS configuration')
        self.startup_check.toggled.connect(self._toggle_startup)
        eg_layout.addWidget(self.startup_check)

        layout.addWidget(enable_group)

        sense_group = QGroupBox('Sensitivity')
        sg_layout = QVBoxLayout(sense_group)
        
        desc = QLabel(
            'Lower values = more aggressive switching.\n'
            'Higher values = more conservative (fewer false positives).'
        )
        desc.setWordWrap(True)
        desc.setStyleSheet('color: #6c7086; font-size: 11px;')
        sg_layout.addWidget(desc)

        slider_row = QHBoxLayout()
        self.sensitivity_slider = QSlider(Qt.Orientation.Horizontal)
        self.sensitivity_slider.wheelEvent = lambda e: e.ignore()
        self.sensitivity_slider.setRange(1, 80)
        self.sensitivity_slider.setTickInterval(5)
        self.sensitivity_slider.setTickPosition(
            QSlider.TickPosition.TicksBelow
        )
        self.sensitivity_slider.valueChanged.connect(
            self._update_delta_label
        )
        self.sensitivity_slider.valueChanged.connect(
            self._apply_settings
        )
        slider_row.addWidget(self.sensitivity_slider)

        # I1: initialise label from slider's actual default, not a hardcoded string.
        _default_delta = self.sensitivity_slider.value() / 10.0
        self.delta_label = QLabel(f'\u0394 = {_default_delta:.1f}')
        self.delta_label.setFixedWidth(60)
        self.delta_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.delta_label.setStyleSheet(
            'color: #89b4fa; font-weight: bold;'
        )
        slider_row.addWidget(self.delta_label)

        sg_layout.addLayout(slider_row)
        layout.addWidget(sense_group)

        # Suspension Group
        suspend_group = QGroupBox('Suspend Hotkey')
        susp_layout = QVBoxLayout(suspend_group)

        susp_desc = QLabel(
            'Press a key combination to temporarily pause auto-switching.\n'
            'Press the same hotkey again to resume early.'
        )
        susp_desc.setWordWrap(True)
        susp_desc.setStyleSheet('color: #6c7086; font-size: 11px;')
        susp_layout.addWidget(susp_desc)

        key_row = QHBoxLayout()
        key_row.addWidget(QLabel('Keybind:'))

        self._suspend_vks = []  # Current recorded VK list
        self._recording_keybind = False

        self.keybind_btn = QPushButton('Not set')
        self.keybind_btn.setFixedHeight(30)
        self.keybind_btn.clicked.connect(self._start_keybind_recording)
        key_row.addWidget(self.keybind_btn)

        clear_btn = QPushButton('Clear keybind')
        clear_btn.setFixedHeight(30)
        clear_btn.setToolTip('Clear keybind')
        clear_btn.clicked.connect(self._clear_keybind)
        key_row.addWidget(clear_btn)

        susp_layout.addLayout(key_row)

        self.suspend_switch_check = QCheckBox('Switch keyboard layout on press')
        self.suspend_switch_check.setStyleSheet('color: #a6adc8;')
        self.suspend_switch_check.toggled.connect(self._apply_settings)
        susp_layout.addWidget(self.suspend_switch_check)

        dur_row = QHBoxLayout()
        dur_row.addWidget(QLabel('Duration (seconds):'))
        self.suspend_duration_spin = QSpinBox()
        self.suspend_duration_spin.wheelEvent = lambda e: e.ignore()
        self.suspend_duration_spin.setRange(5, 300)
        self.suspend_duration_spin.setValue(60)
        self.suspend_duration_spin.setSuffix(' s')
        self.suspend_duration_spin.valueChanged.connect(self._apply_settings)
        dur_row.addWidget(self.suspend_duration_spin)
        susp_layout.addLayout(dur_row)

        layout.addWidget(suspend_group)

        # Debug Mode Group
        debug_group = QGroupBox('Advanced')
        dg_layout = QVBoxLayout(debug_group)

        self.debug_check = QCheckBox('Enable diagnostic logging')
        self.debug_check.setFont(QFont('Segoe UI', 11))
        self.debug_check.setStyleSheet('color: #f38ba8;')
        self.debug_check.toggled.connect(self._toggle_debug_mode)
        dg_layout.addWidget(self.debug_check)

        STORAGE_DIR = os.path.dirname(self.config_path)
        debug_desc = QLabel(
            'Records operational events for troubleshooting.\n'
            f'Diagnostic logs are saved in {STORAGE_DIR}'
        )
        debug_desc.setWordWrap(True)
        debug_desc.setStyleSheet('color: #6c7086; font-size: 10px;')
        dg_layout.addWidget(debug_desc)

        layout.addWidget(debug_group)

        layout.addStretch()
        
        scroll.setWidget(container)
        return scroll

    def _build_blacklist_tab(self):
        """Build the Blacklist manager tab."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(12)

        desc = QLabel(
            'Applications in this list will not trigger '
            'automatic layout switching.'
        )
        desc.setWordWrap(True)
        desc.setStyleSheet('color: #6c7086; font-size: 11px;')
        layout.addWidget(desc)

        self.blacklist_widget = QListWidget()
        layout.addWidget(self.blacklist_widget)

        add_row = QHBoxLayout()
        self.exe_input = QLineEdit()
        self.exe_input.setPlaceholderText('e.g. code.exe')
        self.exe_input.returnPressed.connect(self._add_exe)
        add_row.addWidget(self.exe_input)

        add_btn = QPushButton('Add')
        add_btn.setObjectName('primary_button')
        add_btn.setFixedWidth(60)
        add_btn.clicked.connect(self._add_exe)
        add_row.addWidget(add_btn)
        layout.addLayout(add_row)

        action_row = QHBoxLayout()

        remove_btn = QPushButton('Remove Selected')
        remove_btn.setObjectName('danger_button')
        remove_btn.clicked.connect(self._remove_exe)
        action_row.addWidget(remove_btn)

        action_row.addStretch()

        self.capture_btn = QPushButton('Blacklist latest foreground App: ...')
        self.capture_btn.setToolTip(
            'Add the currently focused application to the blacklist'
        )
        self.capture_btn.clicked.connect(self._capture_foreground)
        action_row.addWidget(self.capture_btn)

        layout.addLayout(action_row)
        return tab

    def _build_language_model_tab(self):
        """Build the Language Model and Technical Apps tab."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet('QScrollArea, #language_model_tab_container { background: transparent; }')

        container = QWidget()
        container.setObjectName('language_model_tab_container')
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)

        # Language Model Group
        model_group = QGroupBox('Model Selection')
        mg_layout = QVBoxLayout(model_group)

        model_desc = QLabel(
            'Standard: General conversational context.\n'
            'Smart: Technical mode in IDEs && Custom Apps, Standard elsewhere.\n'
            'Always Technical: Enhanced for programming terms everywhere.'
        )
        model_desc.setWordWrap(True)
        model_desc.setStyleSheet('color: #6c7086; font-size: 11px;')
        mg_layout.addWidget(model_desc)

        self.model_std_radio = QRadioButton('Standard (Conversational)')
        self.model_smart_radio = QRadioButton('Smart (IDEs && Custom Apps)')
        self.model_tech_radio = QRadioButton('Always Technical')
        
        self.model_std_radio.toggled.connect(lambda checked: checked and self._apply_settings())
        self.model_smart_radio.toggled.connect(lambda checked: checked and self._apply_settings())
        self.model_tech_radio.toggled.connect(lambda checked: checked and self._apply_settings())
        
        mg_layout.addWidget(self.model_std_radio)
        mg_layout.addWidget(self.model_smart_radio)
        mg_layout.addWidget(self.model_tech_radio)

        layout.addWidget(model_group)

        # Custom Technical Apps Group
        apps_group = QGroupBox('Custom Technical Apps')
        ag_layout = QVBoxLayout(apps_group)

        apps_desc = QLabel(
            'When using "Smart" mode, these applications will trigger the '
            'Technical model instead of Standard. Built-in IDEs are already included and will not be shown here.'
        )
        apps_desc.setWordWrap(True)
        apps_desc.setStyleSheet('color: #6c7086; font-size: 11px;')
        ag_layout.addWidget(apps_desc)

        self.tech_apps_widget = QListWidget()
        ag_layout.addWidget(self.tech_apps_widget)

        add_row = QHBoxLayout()
        self.tech_exe_input = QLineEdit()
        self.tech_exe_input.setPlaceholderText('e.g. terminal.exe')
        self.tech_exe_input.returnPressed.connect(self._add_tech_exe)
        add_row.addWidget(self.tech_exe_input)

        self.tech_add_btn = QPushButton('Add')
        self.tech_add_btn.setObjectName('primary_button')
        self.tech_add_btn.setFixedWidth(60)
        self.tech_add_btn.clicked.connect(self._add_tech_exe)
        add_row.addWidget(self.tech_add_btn)
        ag_layout.addLayout(add_row)

        action_row = QHBoxLayout()

        remove_btn = QPushButton('Remove Selected')
        remove_btn.setObjectName('danger_button')
        remove_btn.clicked.connect(self._remove_tech_exe)
        action_row.addWidget(remove_btn)

        action_row.addStretch()

        self.tech_capture_btn = QPushButton('Add latest foreground App: ...')
        self.tech_capture_btn.setToolTip('Add the currently focused application as a custom technical app')
        self.tech_capture_btn.clicked.connect(self._capture_tech_foreground)
        action_row.addWidget(self.tech_capture_btn)

        ag_layout.addLayout(action_row)
        layout.addWidget(apps_group)

        layout.addStretch()
        scroll.setWidget(container)

        return scroll

    def _build_about_tab(self):
        """Build the About/Update tab."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(20)
        layout.setContentsMargins(30, 40, 30, 40)

        # Version Info
        version_label = QLabel(f'Version {self.version}')
        version_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        version_label.setStyleSheet('font-size: 16px; font-weight: bold; color: #89b4fa;')
        layout.addWidget(version_label)

        author_label = QLabel('Created by Ariel')
        author_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        author_label.setStyleSheet('color: #6c7086;')
        layout.addWidget(author_label)

        layout.addSpacing(20)

        # Update Section
        self.update_btn = QPushButton('Check for Updates')
        self.update_btn.setObjectName('primary_button')
        self.update_btn.setFixedHeight(40)
        self.update_btn.clicked.connect(self._check_updates)
        layout.addWidget(self.update_btn)

        self.update_status = QLabel('')
        self.update_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.update_status.setStyleSheet('color: #a6adc8; font-size: 12px;')
        layout.addWidget(self.update_status)

        layout.addStretch()

        # GitHub Link
        github_label = QLabel('<a href="https://github.com/Bumblebee621/SwitchLang" style="color: #89b4fa; text-decoration: none;">GitHub Repository</a>')
        github_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        github_label.setOpenExternalLinks(True)
        layout.addWidget(github_label)

        return tab

    def _check_updates(self):
        """Start the background update check."""
        self.update_btn.setEnabled(False)
        self.update_btn.setText("Checking...")
        self.update_status.setText("")

        self._update_worker = UpdateWorker()
        self._update_worker.finished.connect(self._on_update_check_finished)
        self._update_worker.start()

    def _on_update_check_finished(self, version, url):
        """Handle the result of the update check."""
        self.update_btn.setEnabled(True)
        self.update_btn.setText("Check for Updates")
        
        if not version:
            self.update_status.setText("You are using the latest version.")
            return

        # Update available
        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Icon.Information)
        msg.setWindowTitle("Update Available")
        msg.setText(f"A new version is available: v{version}")
        msg.setInformativeText("Would you like to download and install it now?")
        msg.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        msg.setDefaultButton(QMessageBox.StandardButton.Yes)
        
        if msg.exec() == QMessageBox.StandardButton.Yes:
            self._start_download(url)

    def _start_download(self, url):
        """Start downloading the update."""
        self._progress_dialog = QProgressDialog("Downloading SwitchLang...", None, 0, 100, self)
        self._progress_dialog.setWindowTitle("Downloading Update")
        self._progress_dialog.setWindowModality(Qt.WindowModality.WindowModal)
        self._progress_dialog.setCancelButton(None)
        self._progress_dialog.setMinimumDuration(0)
        self._progress_dialog.show()

        def _on_progress(current, total):
            if total > 0:
                self._progress_dialog.setValue(int((current / total) * 100))

        self._download_worker = DownloadWorker(url)
        self._download_worker.progress.connect(_on_progress)
        self._download_worker.error.connect(self._on_download_error)
        self._download_worker.start()

    def _on_download_error(self, err_msg):
        """Handle download errors."""
        if getattr(self, '_progress_dialog', None) is not None:
            self._progress_dialog.close()
        QMessageBox.critical(self, "Update Error", f"Failed to download update: {err_msg}")

    def _update_status_label(self, checked):
        """Update the status indicator when the toggle changes.

        B3: Use direct setStyleSheet instead of objectName + unpolish/polish,
        which is unreliable in PyQt6 when the object name changes at runtime.
        """
        if checked:
            self.status_label.setText('● Active')
            self.status_label.setStyleSheet('''
                color: #a6e3a1;
                background-color: rgba(166, 227, 161, 0.15);
                border: 1px solid rgba(166, 227, 161, 0.3);
                border-radius: 4px;
                padding: 4px 8px;
                font-weight: bold;
            ''')
        else:
            self.status_label.setText('● Inactive')
            self.status_label.setStyleSheet('''
                color: #f38ba8;
                background-color: rgba(243, 139, 168, 0.15);
                border: 1px solid rgba(243, 139, 168, 0.3);
                border-radius: 4px;
                padding: 4px 8px;
                font-weight: bold;
            ''')

    def _update_delta_label(self, value):
        """Update the delta display when the slider moves."""
        delta = value / 10.0
        self.delta_label.setText(f'\u0394 = {delta:.1f}')

    def _load_config(self):
        """Load settings from config.json into the UI."""
        data = {}
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, 'r', encoding='utf-8-sig') as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    data = loaded
            except (json.JSONDecodeError, OSError):
                data = {}

        self._loading_config = True
        try:
            self.enable_check.setChecked(data.get('enabled', True))
            self._update_status_label(self.enable_check.isChecked())
            self.debug_check.setChecked(data.get('debug_mode', False))
            delta = data.get('baseline_delta', 6.0)
            self.sensitivity_slider.setValue(int(delta * 10))

            # Model Mode
            mode = data.get('model_mode', 'standard')
            if mode == 'technical':
                self.model_tech_radio.setChecked(True)
            elif mode == 'smart':
                self.model_smart_radio.setChecked(True)
            else:
                self.model_std_radio.setChecked(True)

            # Suspension
            self._suspend_vks = data.get('suspend_keybind_vks', [])
            self.keybind_btn.setText(vk_list_to_label(self._suspend_vks))
            self.suspend_duration_spin.setValue(data.get('suspend_duration_sec', 60))
            self.suspend_switch_check.setChecked(data.get('suspend_switch_layout', False))

            self._refresh_blacklist()
            self._refresh_tech_apps()
        finally:
            self._loading_config = False

    def set_enabled(self, enabled):
        """Sync the enabled checkbox and persist config when toggled externally."""
        enabled = bool(enabled)
        if self.enable_check.isChecked() != enabled:
            self.enable_check.setChecked(enabled)
        else:
            self._update_status_label(enabled)
            self._apply_settings()

    def _toggle_startup(self, checked):
        """Toggle the application's launch on startup setting."""
        if not set_startup_enabled(checked):
            self.startup_check.blockSignals(True)
            try:
                self.startup_check.setChecked(not checked)
            finally:
                self.startup_check.blockSignals(False)

    def _apply_settings(self):
        """Save current UI state to config.json and emit signal automatically."""
        if getattr(self, '_loading_config', False):
            return

        data = {}
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, 'r', encoding='utf-8-sig') as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    data = loaded
            except (json.JSONDecodeError, OSError):
                data = {}

        data['enabled'] = self.enable_check.isChecked()
        data['debug_mode'] = self.debug_check.isChecked()
        data['baseline_delta'] = self.sensitivity_slider.value() / 10.0
        data['suspend_keybind_vks'] = self._suspend_vks
        data['suspend_duration_sec'] = self.suspend_duration_spin.value()
        data['suspend_switch_layout'] = self.suspend_switch_check.isChecked()
        
        if self.model_tech_radio.isChecked():
            data['model_mode'] = 'technical'
        elif self.model_smart_radio.isChecked():
            data['model_mode'] = 'smart'
        else:
            data['model_mode'] = 'standard'

        with open(self.config_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4, ensure_ascii=False)

        self.settings_changed.emit(data)

    def _toggle_debug_mode(self, checked):
        """Save the operational diagnostics preference."""
        self._apply_settings()

    def _start_keybind_recording(self):
        """Enter the recording state to capture a new hotkey."""
        self._recording_keybind = True
        self.keybind_btn.setText('Recording...')
        self.keybind_btn.setStyleSheet('background-color: #f9e2af; color: #11111b; font-weight: bold;')
        self.setFocus() # Ensure window captures keys

    def _clear_keybind(self):
        """Reset the suspension hotkey."""
        self._recording_keybind = False
        self._suspend_vks = []
        self.keybind_btn.setText('Not set')
        self.keybind_btn.setStyleSheet('')
        self._apply_settings()

    def keyPressEvent(self, event: QKeyEvent):
        """Intercept keys while recording to capture the suspension hotkey."""
        if not self._recording_keybind:
            if event.key() == Qt.Key.Key_Escape:
                self.close()
                return
            super().keyPressEvent(event)
            return

        key = event.key()
        
        # Don't capture modifiers on their own as the final trigger
        if key in (Qt.Key.Key_Control, Qt.Key.Key_Shift, Qt.Key.Key_Alt, Qt.Key.Key_Meta):
            return

        # Map Qt key + modifiers to VK codes
        vks = []
        mods = event.modifiers()
        if mods & Qt.KeyboardModifier.ControlModifier:
            vks.append(VK_CONTROL)
        if mods & Qt.KeyboardModifier.ShiftModifier:
            vks.append(VK_SHIFT)
        if mods & Qt.KeyboardModifier.AltModifier:
            vks.append(VK_MENU)
        
        # Map the primary key using native virtual key (layout-independent on Windows)
        vk = osapi.native_key_to_vk(event)
        if vk:
            vks.append(vk)
        else:
            # Fallback for keys where nativeVirtualKey might be 0
            vks.append(key & 0xFF)

        self._suspend_vks = vks
        self._recording_keybind = False
        self.keybind_btn.setText(vk_list_to_label(vks))
        self.keybind_btn.setStyleSheet('')
        self._apply_settings()
        self.clearFocus()

    def _add_app(self, input_widget, add_fn, refresh_fn):
        """Generic helper to add an exe name to a manager list."""
        exe = input_widget.text().strip()
        if exe:
            if sys.platform == 'win32' and not exe.lower().endswith('.exe'):
                exe += '.exe'
            add_fn(exe)
            refresh_fn()
            input_widget.clear()

    def _remove_app(self, list_widget, remove_fn, refresh_fn):
        """Generic helper to remove the selected exe from a manager list."""
        item = list_widget.currentItem()
        if item:
            remove_fn(item.text())
            refresh_fn()

    def _add_exe(self):
        """Add a typed exe name to the blacklist."""
        self._add_app(self.exe_input, self.blacklist_manager.add, self._refresh_blacklist)

    def _remove_exe(self):
        """Remove the selected exe from the blacklist."""
        self._remove_app(self.blacklist_widget, self.blacklist_manager.remove, self._refresh_blacklist)

    def _refresh_blacklist(self):
        """Reload the blacklist widget from the manager."""
        self.blacklist_widget.clear()
        for exe in self.blacklist_manager.get_list():
            self.blacklist_widget.addItem(exe)

    def _capture_foreground(self):
        """Blacklist the last non-SwitchLang foreground app."""
        exe = getattr(self, '_last_foreground_exe', None)
        if exe:
            self.blacklist_manager.add(exe)
            self._refresh_blacklist()

    def _add_tech_exe(self):
        """Add a typed exe name to the tech apps list."""
        self._add_app(self.tech_exe_input, self.blacklist_manager.add_tech_app, self._refresh_tech_apps)

    def _remove_tech_exe(self):
        """Remove the selected exe from the tech apps list."""
        self._remove_app(self.tech_apps_widget, self.blacklist_manager.remove_tech_app, self._refresh_tech_apps)

    def _refresh_tech_apps(self):
        """Reload the tech apps widget from the manager."""
        self.tech_apps_widget.clear()
        for exe in self.blacklist_manager.get_tech_apps_list():
            self.tech_apps_widget.addItem(exe)

    def _capture_tech_foreground(self):
        """Add the last non-SwitchLang foreground app to tech apps."""
        exe = getattr(self, '_last_foreground_exe', None)
        if exe:
            self.blacklist_manager.add_tech_app(exe)
            self._refresh_tech_apps()

    def _self_process_names(self):
        """Return process names belonging to SwitchLang itself."""
        names = {'python.exe', 'pythonw.exe', 'switchlang.exe', 'python', 'python3', 'switchlang'}
        exe_name = os.path.basename(sys.executable).lower()
        if exe_name:
            names.add(exe_name)
        if sys.platform.startswith('linux'):
            try:
                with open('/proc/self/comm', 'r', encoding='utf-8') as f:
                    comm = f.read().strip().lower()
                if comm:
                    names.add(comm)
            except OSError:
                pass
        return names

    def _update_foreground_apps(self):
        """Update capture buttons with the current foreground app."""
        exe = self.blacklist_manager.get_foreground_exe()
        if exe and exe.lower() not in self._self_process_names():
            self._last_foreground_exe = exe
        name = getattr(self, '_last_foreground_exe', None)
        if name:
            self.capture_btn.setText(f'Blacklist latest foreground App: {name}')
            self.tech_capture_btn.setText(f'Add latest foreground App: {name}')
        else:
            self.capture_btn.setText('Blacklist latest foreground App')
            self.tech_capture_btn.setText('Add latest foreground App')

    def showEvent(self, event):
        """Start the foreground app polling timer."""
        super().showEvent(event)
        self._update_foreground_apps()
        self._fg_timer.start()

    def closeEvent(self, event):
        """Hide window and stop timer instead of closing."""
        if self._fg_timer is not None:
            self._fg_timer.stop()
        event.ignore()
        self.hide()
