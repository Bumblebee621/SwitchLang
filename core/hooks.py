"""
hooks.py — Runtime OS hook coordinator, concurrency lifecycle, and correction execution.

Connects OS keyboard/mouse hooks (core/osapi.py) to the pure TypingPipeline
(core/engine.py). Owns input-context tracking, suspension hotkeys, background
polling, and the concurrency-safe erase -> layout-toggle -> inject -> replay
correction lifecycle.
"""

import collections
import logging
import threading
import time

from core.engine import VK_RETURN
from core.keymap import vk_to_char
from core.osapi import create_os_backend

logger = logging.getLogger('switchlang.hooks')

_CORRECTION_STEP_DELAY = 0.005  # seconds between correction sub-steps
_CAPS_POLL_ATTEMPTS = 30        # max 5ms polls (150ms) waiting for OS Caps Lock to clear


class HookManager:
    """Manages global OS hooks, focus/context generations, and async corrections."""

    def __init__(self, pipeline, blacklist, config, os_backend=None):
        """Initialize the runtime hook coordinator.

        Args:
            pipeline: TypingPipeline instance for pure keystream evaluation.
            blacklist: BlacklistManager instance for app-specific disabling.
            config: Dict of configuration values from config.json.
            os_backend: OSBackend instance (defaults to the current platform backend).
        """
        self.pipeline = pipeline
        self.blacklist = blacklist
        self.config = config
        self.os_backend = os_backend if os_backend is not None else create_os_backend()

        self.enabled = config.get('enabled', True)
        self.debug_mode = config.get('debug_mode', False)
        self.idle_timeout = config.get('idle_timeout_seconds', 15.0)

        # Concurrency state for in-flight corrections and context cancellation.
        self.is_correcting = False
        self.pending_queue = collections.deque()
        self._context_lock = threading.RLock()
        self._input_context = None
        self._context_generation = 0
        self._sample_sequence = 0
        self._published_sequence = 0
        self._correction_generation = None
        self._correction_target = None

        self._running = False
        self._stop_event = threading.Event()
        self._fg_thread = None
        self._switch_thread = None
        self._layout_threads = []

        # Cached OS state updated on the 100ms polling thread.
        self._cached_layout = 'en'
        self._cached_blacklisted = False
        self._cached_is_ide_editor = False

        # Suspension hotkey (frozenset of VK codes, or empty if disabled).
        self._suspend_keybind = frozenset(config.get('suspend_keybind_vks', []))
        self._suspend_duration = config.get('suspend_duration_sec', 60)
        self._suspend_switch_layout = config.get('suspend_switch_layout', False)
        self._suspended_until = 0.0
        self._on_suspend_callback = None

    def set_enabled(self, enabled):
        """Enable or disable the engine logic (tray-accessible)."""
        self.enabled = enabled
        logger.info('Engine %s', 'enabled' if enabled else 'disabled')

    def set_debug_mode(self, enabled):
        """Enable operational diagnostics without recording typed text."""
        self.debug_mode = enabled
        logger.info('Debug Mode %s', 'enabled' if enabled else 'disabled')

    def set_on_suspend_callback(self, callback):
        """Set a callback for when the engine is suspended/resumed (e.g. for UI)."""
        self._on_suspend_callback = callback

    @property
    def model_mode(self):
        return self.pipeline.model_mode

    def set_suspend_config(self, keybind_vks, duration_sec, switch_layout=False):
        """Update the suspension hotkey and duration at runtime."""
        with self._context_lock:
            self._suspend_keybind = frozenset(keybind_vks)
            self._suspend_duration = duration_sec
            self._suspend_switch_layout = switch_layout

    def set_model_mode(self, mode):
        """Update the model selection mode (standard, smart, technical)."""
        with self._context_lock:
            self.pipeline.apply_config(model_mode=mode)

    def apply_config(self, config_data):
        """Apply new configuration values at runtime."""
        with self._context_lock:
            self.set_enabled(config_data.get('enabled', True))
            self.set_debug_mode(config_data.get('debug_mode', False))
            self.idle_timeout = config_data.get('idle_timeout_seconds', 15.0)
            self.pipeline.apply_config(
                baseline_delta=config_data.get('baseline_delta', 6.0),
                alpha=config_data.get('sensitivity_alpha', 0.1),
                model_mode=config_data.get('model_mode', 'standard'),
            )
            self.set_suspend_config(
                config_data.get('suspend_keybind_vks', []),
                config_data.get('suspend_duration_sec', 60),
                config_data.get('suspend_switch_layout', False),
            )

    @property
    def is_suspended(self):
        """True if the engine is currently in a temporary suspension."""
        return time.monotonic() < self._suspended_until

    @property
    def correction_status(self):
        if self._input_context is None:
            return ('Auto-correction paused: active layout unavailable. '
                    'On GNOME, turn off per-window input sources.')
        return ''

    def _check_suspend_hotkey(self, vk):
        """Check if the current modifier+key state matches the suspend keybind."""
        if not self._suspend_keybind:
            return False

        currently_held = self.pipeline.held_modifiers
        currently_held.add(vk)

        if currently_held == self._suspend_keybind:
            if self.is_suspended:
                self._suspended_until = 0.0
                logger.info('Suspension cancelled by hotkey')
            else:
                self._suspended_until = time.monotonic() + self._suspend_duration
                self._fire_cre('engine_suspend')
                logger.info('Engine suspended for %d seconds', self._suspend_duration)

                if self._suspend_switch_layout:
                    target = 'he' if self._cached_layout == 'en' else 'en'
                    self._cached_layout = target
                    self._start_layout_change(target)
                    logger.info('Layout switched to %s on suspend', target)

            if self._on_suspend_callback:
                self._on_suspend_callback(self.is_suspended)
            return True
        return False

    def _fire_cre(self, reason):
        """Context Resumption Event — invalidate corrections and reset typing state."""
        with self._context_lock:
            self._context_generation += 1
            self.pipeline.reset(reason=reason)

    def _refresh_input_context(self):
        """Publish one coherent sample; a context loss cancels old corrections."""
        with self._context_lock:
            self._sample_sequence += 1
            sequence = self._sample_sequence
        # GNOME runs subprocesses here; never hold the keyboard's state lock.
        context = self.os_backend.get_input_context()
        with self._context_lock:
            if sequence < self._published_sequence:
                return self._input_context
            self._published_sequence = sequence
            if context is not None and context.layout not in ('en', 'he'):
                context = None
            previous = self._input_context
            if context != previous:
                own_layout_change = (
                    self.is_correcting and context is not None and previous is not None
                    and context.identity == previous.identity
                    and context.layout == self._correction_target
                )
                if not own_layout_change:
                    self._fire_cre('input_context_change')
            elif context is None and self.pipeline.has_pending_text:
                self._fire_cre('input_context_unavailable')
            self._input_context = context
            self._cached_layout = context.layout if context else 'unknown'
            return context

    # -------------------------------------------------------------------------
    # CORRECTION EXECUTION & REPLAY LIFECYCLE
    # -------------------------------------------------------------------------

    def _start_correction(self, plan):
        """Lock correction ownership synchronously and launch the worker thread."""
        logger.info('Layout correction requested')
        self._correction_generation = self._context_generation
        self._correction_target = plan.target_layout
        self.is_correcting = True

        self._switch_thread = threading.Thread(
            target=self._do_switch,
            args=(plan,),
            daemon=True,
            name='SwitchThread',
        )
        try:
            self._switch_thread.start()
        except Exception:
            self.is_correcting = False
            self._correction_generation = None
            self._correction_target = None
            self._switch_thread = None
            self._fire_cre('correction_start_failed')
            raise

    def _execute_plan(self, plan):
        """Run the OS erase -> toggle -> inject steps, aborting on context change."""
        if plan.is_retroactive:
            logger.info('Retroactive correction requested')
        else:
            logger.info('Correction requested')

        if not self._correction_is_current():
            return None
        current_layout = self.os_backend.get_current_layout()
        if current_layout not in ('en', 'he') or not self._correction_is_current():
            return None
        if not plan.fix_caps and current_layout == plan.target_layout:
            return None

        # Clear physically held Shift (e.g. from '!', '(', ')', or Shift+Enter) so
        # injected characters and GNOME layout shortcuts aren't shifted.
        self.os_backend.release_shift()

        # Overwrite any inline autocomplete forward-selection before backspacing.
        dummy_char = 'ש' if plan.target_layout == 'he' else 'q'
        self.os_backend.send_string_as_keys(dummy_char, current_layout)
        erase_len = plan.erase_len + 1

        if not self._correction_is_current():
            return None
        self.os_backend.send_backspaces(erase_len)
        time.sleep(_CORRECTION_STEP_DELAY)

        current_layout = self.os_backend.get_current_layout()
        if not self._correction_is_current():
            return None
        if plan.target_layout != current_layout:
            try:
                self.os_backend.toggle_layout(plan.target_layout)
            except Exception:  # the word is already erased; the same keys under the old layout restore it
                logger.error('Layout switch failed; retyping the original keys')

        if not self._correction_is_current():
            return None
        actual_layout = self.os_backend.get_current_layout()
        if actual_layout not in ('en', 'he') or not self._correction_is_current():
            return None

        if (plan.fix_caps and actual_layout == plan.target_layout
                and self.os_backend.is_caps_lock_on() is not False):
            self.os_backend.toggle_caps_lock()
            time.sleep(_CORRECTION_STEP_DELAY)
            for _ in range(_CAPS_POLL_ATTEMPTS):
                if self.os_backend.is_caps_lock_on() is not True:
                    break
                with self._context_lock:
                    still_current = (
                        self._running and self.enabled and not self.is_suspended
                        and self._correction_generation == self._context_generation
                    )
                if not still_current:
                    return None
                time.sleep(_CORRECTION_STEP_DELAY)
            if not self._correction_is_current():
                return None

        self.os_backend.send_string_as_keys(plan.inject_text, plan.target_layout)
        time.sleep(_CORRECTION_STEP_DELAY)

        # Send Enter as a real VK keypress so apps like Discord recognise it.
        if plan.send_enter and actual_layout == plan.target_layout and self._correction_is_current():
            self.os_backend.send_vk_key(VK_RETURN, shift=plan.enter_shift)
            time.sleep(_CORRECTION_STEP_DELAY)
        return actual_layout

    def _do_switch(self, plan):
        """Execute a CorrectionPlan and drain/integrate queued keys safely."""
        completed = False
        try:
            actual_layout = self._execute_plan(plan)
            if actual_layout is None:
                return

            caps_still_on = plan.fix_caps and (self.os_backend.is_caps_lock_on() is True)
            correction_ok = (actual_layout == plan.target_layout and not caps_still_on)

            with self._context_lock:
                if not correction_ok:
                    self.pipeline.clear_buffers_and_history()

            # Pop, replay, and integrate one key while holding _context_lock so a
            # cancel/navigation key cannot overtake an already-popped key or inject
            # it into a new window, and empty-queue release stays atomic.
            while True:
                if not self._correction_is_current():
                    return
                with self._context_lock:
                    if self._correction_generation != self._context_generation:
                        return
                    if not self.pending_queue:
                        self.pipeline.reset_threshold(reason='layout_switch')
                        self._correction_generation = None
                        self._correction_target = None
                        self.is_correcting = False
                        completed = True
                        return
                    q_vk, q_shift, q_caps = self.pending_queue.popleft()
                    replay_caps = (self.os_backend.is_caps_lock_on() is True) if plan.fix_caps else q_caps
                    ch = vk_to_char(q_vk, q_shift, layout=actual_layout, caps_lock=replay_caps)
                    if not correction_ok or not ch or q_vk == VK_RETURN:
                        self.os_backend.send_vk_key(q_vk, shift=q_shift)
                    else:
                        self.os_backend.send_string_as_keys(ch, actual_layout)
                    if correction_ok:
                        self.pipeline.integrate_replayed_key(q_vk, q_shift, replay_caps, actual_layout)
        except Exception:
            logger.error('Error in switch thread')
        finally:
            if not completed:
                with self._context_lock:
                    if self.pending_queue:
                        logger.warning('Correction cancelled; discarding %d old-context queued keys',
                                       len(self.pending_queue))
                    self.pending_queue.clear()
                    self._fire_cre('correction_cancelled')
                    self.is_correcting = False
                    self._correction_generation = None
                    self._correction_target = None

    def _correction_is_current(self):
        if not self._running or not self.enabled or self.is_suspended:
            return False
        context = self._refresh_input_context()
        with self._context_lock:
            return (context is not None
                    and self._correction_generation == self._context_generation)

    # -------------------------------------------------------------------------
    # OS KEY ENTRY, POLLING & LIFECYCLE
    # -------------------------------------------------------------------------

    def _on_key(self, vk, is_down):
        """Handle one physical key event from the OS layer.

        Returns:
            True to BLOCK the key from reaching the target application.
        """
        fresh = True
        if self._running and self.os_backend.check_context_on_key:
            fresh = self._refresh_input_context() is not None
        with self._context_lock:
            return self._on_key_locked(vk, is_down, fresh)

    def _on_key_locked(self, vk, is_down, fresh=True):
        if self.pipeline.update_modifier(vk, is_down):
            return False
        if not is_down:
            return False
        if self._check_suspend_hotkey(vk):
            return False
        if not fresh or (self._running and self._input_context is None):
            return False

        # Cursor movement, shortcuts, Tab, and Caps Lock invalidate even an in-flight correction.
        break_reason = self.pipeline.context_break_reason(vk)
        if break_reason is not None:
            self._fire_cre(break_reason)
            return False

        if self.is_correcting:
            if self._correction_generation != self._context_generation:
                return False
            caps_lock = self.os_backend.is_caps_lock_on()
            self.pending_queue.append((vk, self.pipeline.shift_pressed, caps_lock))
            return True

        if not self.enabled or self.is_suspended or self._cached_blacklisted:
            return False

        decision = self.pipeline.process_key(
            vk,
            layout=self._cached_layout,
            caps_lock=self.os_backend.is_caps_lock_on(),
            is_ide=self._cached_is_ide_editor,
        )
        if decision.plan is not None:
            self._start_correction(decision.plan)
        return decision.block

    def _poll_foreground_window(self):
        """Poll OS state (layout/blacklist/idle timeout) every 100ms."""
        while self._running:
            try:
                self._refresh_input_context()

                exe = self.os_backend.get_foreground_exe()
                is_blacklisted = exe in self.blacklist.blacklisted
                if not is_blacklisted:
                    try:
                        is_blacklisted = self.os_backend.is_password_field_active()
                    except Exception:
                        logger.debug('Error checking password field')
                self._cached_blacklisted = is_blacklisted
                self._cached_is_ide_editor = self.blacklist.is_ide_editor(exe)

                with self._context_lock:
                    if self.enabled and self.pipeline.check_idle_timeout(self.idle_timeout):
                        self._fire_cre('idle_timeout')
                        self.pipeline.record_activity()
            except Exception:
                logger.error('Error in foreground poll')

            self._stop_event.wait(0.1)

    def start(self):
        """Launch the OS hooks and the OS polling thread."""
        if self._running:
            return
        if any(thread and thread.is_alive() for thread in
               [self._fg_thread, self._switch_thread, *self._layout_threads]):
            raise RuntimeError('Previous input workers are still shutting down')
        self._stop_event.clear()
        self._running = True

        self._refresh_input_context()
        logger.info('Initial layout: %s', self._cached_layout)
        logger.info('Per-window input preference: %s', self.os_backend.get_per_window_layout_enabled())

        try:
            self.os_backend.start_hooks(self._on_key, lambda: self._fire_cre('mouse_click'))
        except Exception:
            self.stop()
            raise

        self._fg_thread = threading.Thread(
            target=self._poll_foreground_window,
            daemon=True,
            name='ForegroundPollThread',
        )
        self._fg_thread.start()
        logger.info('All hooks and polling threads started')

    def _start_layout_change(self, target):
        """Track suspension-triggered layout work so shutdown can wait for it."""
        def change_layout():
            try:
                if self._running:
                    self.os_backend.toggle_layout(target)
            except Exception:
                logger.error('Suspension layout change failed')

        self._layout_threads = [thread for thread in self._layout_threads if thread.is_alive()]
        worker = threading.Thread(target=change_layout, daemon=True, name='SuspendLayoutThread')
        self._layout_threads.append(worker)
        worker.start()

    def stop(self):
        """Cancel correction, release devices, and retire all workers before reuse."""
        self._running = False
        self._stop_event.set()
        with self._context_lock:
            self._fire_cre('shutdown')
            self._input_context = None
            self.pending_queue.clear()
            self._correction_generation = None
            self._correction_target = None
        self.os_backend.stop_hooks()
        workers = [self._fg_thread, self._switch_thread, *self._layout_threads]
        for worker in workers:
            if worker and worker is not threading.current_thread():
                worker.join(timeout=2.0)
        if any(worker and worker.is_alive() for worker in workers):
            raise RuntimeError('Input worker did not stop; service restart required')
        with self._context_lock:
            self.pipeline.clear_buffers_and_history()
            self.pipeline.clear_modifiers()
            self.pending_queue.clear()
            self.is_correcting = False
            self._input_context = None
            self._cached_layout = 'unknown'
            self._suspended_until = 0.0
        self._layout_threads.clear()
        logger.info('All hooks stopped')
