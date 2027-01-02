"""
engine.py — Pure in-process typing, scoring, sensitivity, and correction-plan pipeline.

Combines two-tier language evaluation (collision set + quadgram scoring),
dynamic Δ threshold decay, word/shadow buffering, lookback history, and
CorrectionPlan calculation behind a pure interface with no OS or thread state.
"""

import collections
from dataclasses import dataclass
import json
import logging
import os
import time

from core.keymap import SHIFTED_DELIMITER_VKS, get_both_chars, shadow

logger = logging.getLogger(__name__)

# Mid-word evidence this far past delta switches on one keystroke instead of waiting for a
# second confirmation. Not tuned yet; evaluation/benchmark.py --fast-margin sweeps it.
FAST_SWITCH_MARGIN = 3.5

# Virtual Key (VK) Constants
VK_SHIFT = 0x10
VK_LSHIFT = 0xA0
VK_RSHIFT = 0xA1
VK_CONTROL = 0x11
VK_LCONTROL = 0xA2
VK_RCONTROL = 0xA3
VK_MENU = 0x12   # Alt
VK_LMENU = 0xA4
VK_RMENU = 0xA5
VK_LWIN = 0x5B   # Super / Windows key
VK_RWIN = 0x5C
VK_RETURN = 0x0D
VK_SPACE = 0x20
VK_BACK = 0x08
VK_TAB = 0x09
VK_CAPITAL = 0x14
VK_A = 0x41

NAVIGATION_VKS = frozenset({
    0x21, 0x22,  # Page Up, Page Down
    0x23, 0x24,  # End, Home
    0x25, 0x26, 0x27, 0x28,  # Left, Up, Right, Down
})

DELIMITER_VKS = frozenset({VK_SPACE, VK_RETURN})
DELIMITER_CHARS = {VK_SPACE: ' ', VK_RETURN: '\n'}

_SHIFT_VKS = frozenset({VK_SHIFT, VK_LSHIFT, VK_RSHIFT})
_CTRL_VKS = frozenset({VK_CONTROL, VK_LCONTROL, VK_RCONTROL})
_ALT_VKS = frozenset({VK_MENU, VK_LMENU, VK_RMENU})
_WIN_VKS = frozenset({VK_LWIN, VK_RWIN})

_WordEntry = collections.namedtuple(
    '_WordEntry',
    ['active', 'shadow', 'delimiter', 'is_colliding', 'is_ambiguous', 'evidence',
     'shift_history', 'delimiter_shadow'],
    defaults=((), None),
)


@dataclass(frozen=True)
class CorrectionPlan:
    """Data-only description of an OS layout correction to execute."""
    erase_len: int
    inject_text: str
    target_layout: str
    fix_caps: bool = False
    send_enter: bool = False
    enter_shift: bool = False
    is_retroactive: bool = False


@dataclass(frozen=True)
class KeyDecision:
    """Outcome of feeding one key event into TypingPipeline."""
    block: bool = False
    plan: CorrectionPlan | None = None
    invalidated: bool = False
    break_reason: str | None = None


class ThresholdDecay:
    """Dynamic decision threshold Δ that grows as consecutive words pass without switching."""

    __slots__ = ('baseline_delta', 'alpha', 'p', '_delta', '_word_count')

    def __init__(self, baseline_delta=6.0, alpha=0.1, p=2.0):
        self.baseline_delta = baseline_delta
        self.alpha = alpha
        self.p = p
        self._delta = baseline_delta
        self._word_count = 0

    @property
    def delta(self):
        return self._delta

    def on_word_complete(self):
        self._word_count += 1
        self._delta = self.baseline_delta + self.alpha * (self._word_count ** self.p)

    def reset(self, reason='unknown'):
        logger.debug('Threshold reset (reason=%s) delta %.2f -> %.2f',
                     reason, self._delta, self.baseline_delta)
        self._word_count = 0
        self._delta = self.baseline_delta

    def update_config(self, baseline_delta=None, alpha=None, p=None):
        if baseline_delta is not None:
            self.baseline_delta = baseline_delta
        if alpha is not None:
            self.alpha = alpha
        if p is not None:
            self.p = p
        self.reset(reason='config_update')


class EvaluationEngine:
    """Two-tier language scorer: collision exclusion followed by quadgram scoring."""

    def __init__(self, en_model, he_model, collisions_path=None,
                 en_so_model=None, model_mode='standard'):
        self.en_model = en_model
        self.he_model = he_model
        self.en_so_model = en_so_model
        self.model_mode = model_mode

        self.collisions = set()
        if collisions_path and os.path.exists(collisions_path):
            with open(collisions_path, 'r', encoding='utf-8') as f:
                self.collisions = set(json.load(f))

    def set_model_mode(self, mode):
        """Switch between standard, smart, and technical model modes."""
        if mode in ('standard', 'smart', 'technical'):
            self.model_mode = mode
            logger.info('Model mode switched to: %s', mode)
        else:
            logger.warning('Invalid model mode ignored')

    def check_collision(self, s_active, s_shadow):
        """Tier 1: Check if either string is a known shadow collision."""
        return (
            s_active.lower() in self.collisions
            or s_shadow.lower() in self.collisions
        )

    def _score_text_en(self, text, mode=None):
        """Score text using English model(s) based on current mode."""
        effective_mode = mode if mode is not None else self.model_mode
        score_std = self.en_model.score(text)
        if effective_mode == 'technical' and self.en_so_model:
            score_so = self.en_so_model.score(text)
            return max(score_std, score_so)
        return score_std

    @staticmethod
    def accumulate(prev, diff, is_colliding):
        """CUSUM update of switch evidence carried across words.

        Clamped at 0 so correct words can't bury a later mistake;
        collisions are valid in both layouts, so they carry no evidence.
        """
        return prev if is_colliding else max(0.0, prev + diff)

    def evaluate(self, s_active, s_shadow, delta,
                 current_layout='en', on_delimiter=False, mode=None, evidence=0.0):
        """Run the full two-tier scoring pipeline."""
        if len(s_active) < 2:
            return False, 0.0, False, True

        is_colliding = self.check_collision(s_active, s_shadow)
        is_ambiguous = False

        # Prepend a space because buffer_active always represents a word start.
        eval_active = ' ' + s_active
        eval_shadow = ' ' + s_shadow

        if on_delimiter:
            eval_active += ' '
            eval_shadow += ' '

        if current_layout == 'en':
            score_active = self._score_text_en(eval_active, mode=mode)
            score_shadow = self.he_model.score(eval_shadow)
        else:
            score_active = self.he_model.score(eval_active)
            score_shadow = self._score_text_en(eval_shadow, mode=mode)

        score_diff = score_shadow - score_active

        if is_colliding:
            should_switch = False
        else:
            total = score_diff + evidence
            should_switch = total > delta
            if not should_switch and total > 0:
                is_ambiguous = True

        return should_switch, score_diff, is_colliding, is_ambiguous


class TypingPipeline:
    """Pure in-process state machine for buffering, scoring, and correction planning."""

    def __init__(self, engine=None, baseline_delta=6.0, alpha=0.1,
                 model_mode=None, p=2.0,
                 fast_margin=FAST_SWITCH_MARGIN, req_confirmations=2,
                 now=None):
        self.engine = engine
        if model_mode is not None:
            self.model_mode = model_mode
        elif engine is not None and isinstance(getattr(engine, 'model_mode', None), str):
            self.model_mode = engine.model_mode
        else:
            self.model_mode = 'standard'
        self._threshold = ThresholdDecay(baseline_delta=baseline_delta, alpha=alpha, p=p)
        self._fast_margin = fast_margin
        self._req_confirmations = req_confirmations
        self._last_activity_time = time.monotonic() if now is None else now

        self._buffer_active = ''
        self._buffer_shadow = ''
        self._consecutive_midword_hits = 0
        self._letter_shift_history = []
        self._history = collections.deque(maxlen=50)

        self._shift_vks = set()
        self._ctrl_vks = set()
        self._alt_vks = set()
        self._win_vks = set()

    @classmethod
    def from_models(cls, en_model, he_model, collisions_path=None,
                    en_so_model=None, model_mode='standard',
                    baseline_delta=6.0, alpha=0.1):
        """Construct a TypingPipeline with its own EvaluationEngine."""
        engine = EvaluationEngine(
            en_model, he_model,
            collisions_path=collisions_path,
            en_so_model=en_so_model,
            model_mode=model_mode,
        )
        return cls(
            engine=engine,
            baseline_delta=baseline_delta,
            alpha=alpha,
            model_mode=model_mode,
        )

    @property
    def buffer_active(self):
        return self._buffer_active

    @property
    def buffer_shadow(self):
        return self._buffer_shadow

    @property
    def delta(self):
        return self._threshold.delta

    @property
    def baseline_delta(self):
        return self._threshold.baseline_delta

    @property
    def evidence(self):
        return self._history[-1].evidence if self._history else 0.0

    @property
    def has_pending_text(self):
        return bool(self._buffer_active or self._history)

    @property
    def shift_pressed(self):
        return bool(self._shift_vks)

    @property
    def ctrl_pressed(self):
        return bool(self._ctrl_vks)

    @property
    def alt_pressed(self):
        return bool(self._alt_vks)

    @property
    def win_pressed(self):
        return bool(self._win_vks)

    @property
    def held_modifiers(self):
        """Canonical modifier VKs currently held (for hotkey matching)."""
        held = set()
        if self._ctrl_vks:
            held.add(VK_CONTROL)
        if self._shift_vks:
            held.add(VK_SHIFT)
        if self._alt_vks:
            held.add(VK_MENU)
        return held

    def apply_config(self, baseline_delta=None, alpha=None, model_mode=None):
        """Update scoring and threshold configuration at runtime."""
        if baseline_delta is not None or alpha is not None:
            self._threshold.update_config(baseline_delta=baseline_delta, alpha=alpha)
        if model_mode is not None:
            if model_mode in ('standard', 'smart', 'technical'):
                self.model_mode = model_mode
                if self.engine is not None:
                    self.engine.model_mode = model_mode
                logger.info('Model mode set to: %s', model_mode)
            else:
                logger.warning('Invalid model mode ignored')

    def update_modifier(self, vk, is_down):
        """Update held-modifier state; return True if vk is a modifier key."""
        if vk in _SHIFT_VKS:
            target = self._shift_vks
        elif vk in _CTRL_VKS:
            target = self._ctrl_vks
        elif vk in _ALT_VKS:
            target = self._alt_vks
        elif vk in _WIN_VKS:
            target = self._win_vks
        else:
            return False
        if is_down:
            target.add(vk)
        else:
            target.discard(vk)
        return True

    def clear_modifiers(self):
        self._shift_vks.clear()
        self._ctrl_vks.clear()
        self._alt_vks.clear()
        self._win_vks.clear()

    def context_break_reason(self, vk):
        """Return the CRE reason if vk breaks typing context, else None."""
        if vk in NAVIGATION_VKS:
            return 'navigation_key'
        if self._win_vks:
            return 'super_key'
        if self._ctrl_vks:
            return 'ctrl_shortcut'
        if self._alt_vks:
            return 'alt_shortcut'
        if vk == VK_TAB:
            return 'tab_key'
        if vk == VK_CAPITAL:
            return 'caps_lock'
        return None

    def record_activity(self, now=None):
        self._last_activity_time = time.monotonic() if now is None else now

    def check_idle_timeout(self, idle_timeout_seconds, now=None):
        current = time.monotonic() if now is None else now
        return (current - self._last_activity_time) > idle_timeout_seconds

    def reset(self, reason='unknown'):
        """Context Resumption Event — reset threshold, buffers, and history."""
        self._threshold.reset(reason=reason)
        self.clear_buffers_and_history()

    def clear_buffers_and_history(self):
        """Drop partial word and lookback history without changing threshold."""
        self._clear_buffers()
        self._history.clear()

    def reset_threshold(self, reason='layout_switch'):
        """Reset dynamic Δ after a completed switch while keeping live buffers."""
        self._threshold.reset(reason=reason)

    def _clear_buffers(self):
        self._buffer_active = ''
        self._buffer_shadow = ''
        self._consecutive_midword_hits = 0
        self._letter_shift_history.clear()

    def _is_all_shift_word(self, caps_lock):
        return bool(
            not caps_lock
            and self._letter_shift_history
            and all(shifted for _, shifted in self._letter_shift_history)
        )

    @staticmethod
    def _input_state(layout, caps_lock):
        """Derive (effective_layout, target_layout, fix_caps) from OS (layout, caps_lock).

        Under Hebrew SI-1452 + Caps Lock, alpha keys output English, so evaluation
        treats the typed text as English and targets Hebrew. Any switch targeting
        Hebrew while Caps Lock is on must turn Caps Lock off so Hebrew prints.
        """
        effective_layout = 'en' if (layout == 'he' and caps_lock) else layout
        target_layout = 'he' if effective_layout == 'en' else 'en'
        fix_caps = bool(caps_lock and target_layout == 'he')
        return effective_layout, target_layout, fix_caps

    def _append_char(self, vk, shift, caps_lock, layout):
        en_char, he_char = get_both_chars(vk, shift, caps_lock)
        if en_char is None:
            return False
        is_alpha = 0x41 <= vk <= 0x5A
        if is_alpha:
            self._letter_shift_history.append((len(self._buffer_active), shift))
        if layout == 'he' and caps_lock:
            # Alpha keys emit English on screen; non-alpha Hebrew keys stay Hebrew.
            self._buffer_active += en_char if is_alpha else he_char
            self._buffer_shadow += he_char
        elif layout == 'en':
            self._buffer_active += en_char
            self._buffer_shadow += he_char
        else:
            self._buffer_active += he_char
            self._buffer_shadow += en_char
        return True

    def _backspace_current_word(self):
        self._buffer_active = self._buffer_active[:-1]
        self._buffer_shadow = self._buffer_shadow[:-1]
        while self._letter_shift_history and self._letter_shift_history[-1][0] >= len(self._buffer_active):
            self._letter_shift_history.pop()

    def _build_correction_block(self):
        block = []
        for entry in reversed(self._history):
            if entry.is_colliding or entry.is_ambiguous:
                block.append(entry)
            else:
                break
        block.reverse()
        return block

    def _build_correction_plan(self, layout, delimiter_char=None,
                               caps_fix=False, delimiter_shift=False):
        target = 'he' if caps_fix else ('he' if layout == 'en' else 'en')
        correction_block = self._build_correction_block()
        needs_vk_return = (delimiter_char == '\n')

        # Mid-word trigger keys are blocked from reaching the app, so erase one fewer char.
        erase_len = len(self._buffer_active) - (1 if delimiter_char is None else 0)
        if correction_block:
            parts = []
            for entry in correction_block:
                erase_len += len(entry.active) + len(entry.delimiter)
                parts.append(entry.shadow)
                parts.append(entry.delimiter if entry.delimiter_shadow is None else entry.delimiter_shadow)
            parts.append(self._buffer_shadow)
            if delimiter_char and not needs_vk_return:
                parts.append(delimiter_char)
            inject_text = ''.join(parts)
            is_retroactive = True
        else:
            inject_text = self._buffer_shadow
            if delimiter_char and not needs_vk_return:
                inject_text += delimiter_char
            is_retroactive = False

        return CorrectionPlan(
            erase_len=erase_len,
            inject_text=inject_text,
            target_layout=target,
            fix_caps=caps_fix,
            send_enter=needs_vk_return,
            enter_shift=bool(delimiter_shift) if needs_vk_return else False,
            is_retroactive=is_retroactive,
        )

    def _evaluate(self, effective_layout, on_delimiter=False, is_ide=False):
        eff_mode = self.model_mode
        if eff_mode == 'smart':
            eff_mode = 'technical' if is_ide else 'standard'
        should_switch, diff, is_colliding, is_ambiguous = self.engine.evaluate(
            self._buffer_active,
            self._buffer_shadow,
            self._threshold.delta,
            current_layout=effective_layout,
            on_delimiter=on_delimiter,
            mode=eff_mode,
            evidence=self.evidence,
        )
        logger.debug('Evaluation completed; switch=%s', should_switch)
        return should_switch, diff, is_colliding, is_ambiguous

    def on_key(self, vk, is_down, layout='en', caps_lock=False, is_ide=False, now=None):
        """Process any physical key event (including modifiers and key-up)."""
        if self.update_modifier(vk, is_down) or not is_down:
            return KeyDecision()
        return self.process_key(vk, layout=layout, caps_lock=caps_lock, is_ide=is_ide, now=now)

    def process_key(self, vk, layout='en', caps_lock=False, is_ide=False, now=None):
        """Process one non-modifier key-down event and return a KeyDecision."""
        reason = self.context_break_reason(vk)
        if reason is not None:
            self.reset(reason=reason)
            return KeyDecision(invalidated=True, break_reason=reason)

        self.record_activity(now=now)

        # Backspace
        if vk == VK_BACK:
            self._consecutive_midword_hits = 0
            if self._buffer_active:
                self._backspace_current_word()
            elif self._history:
                last = self._history[-1]
                if len(last.delimiter) > 1:
                    new_shadow = (None if last.delimiter_shadow is None
                                  else last.delimiter_shadow[:-1])
                    self._history[-1] = last._replace(
                        delimiter=last.delimiter[:-1],
                        delimiter_shadow=new_shadow,
                    )
                else:
                    prev = self._history.pop()
                    self._buffer_active = prev.active
                    self._buffer_shadow = prev.shadow
                    self._letter_shift_history = list(prev.shift_history)
            return KeyDecision()

        # Delimiters (Space, Enter, or shifted ! ( )) — word-level evaluation
        is_punct_delim = self.shift_pressed and vk in SHIFTED_DELIMITER_VKS
        if vk in DELIMITER_VKS or is_punct_delim:
            effective_layout, target_layout, caps_fix = self._input_state(layout, caps_lock)
            if is_punct_delim:
                en_delim, he_delim = SHIFTED_DELIMITER_VKS[vk]
                active_delim = en_delim if layout == 'en' else he_delim
                shadow_delim = he_delim if target_layout == 'he' else en_delim
            else:
                active_delim = DELIMITER_CHARS.get(vk, ' ')
                shadow_delim = active_delim

            if self._buffer_active:
                if layout == 'he' and self._is_all_shift_word(caps_lock):
                    self.clear_buffers_and_history()
                    self._threshold.on_word_complete()
                    return KeyDecision()

                should_switch, diff, is_colliding, is_ambiguous = self._evaluate(
                    effective_layout, on_delimiter=True, is_ide=is_ide
                )
                if should_switch:
                    plan = self._build_correction_plan(
                        layout=layout,
                        delimiter_char=shadow_delim,
                        caps_fix=caps_fix,
                        delimiter_shift=self.shift_pressed,
                    )
                    self.clear_buffers_and_history()
                    return KeyDecision(block=True, plan=plan)

                if vk == VK_RETURN:
                    self.clear_buffers_and_history()
                else:
                    self._history.append(_WordEntry(
                        active=self._buffer_active,
                        shadow=self._buffer_shadow,
                        delimiter=active_delim,
                        is_colliding=is_colliding,
                        is_ambiguous=is_ambiguous,
                        evidence=EvaluationEngine.accumulate(self.evidence, diff, is_colliding),
                        shift_history=tuple(self._letter_shift_history),
                        delimiter_shadow=shadow_delim,
                    ))
                self._threshold.on_word_complete()
            elif self._history:
                if vk == VK_RETURN:
                    self.clear_buffers_and_history()
                else:
                    last = self._history.pop()
                    prev_shadow = last.delimiter if last.delimiter_shadow is None else last.delimiter_shadow
                    self._history.append(last._replace(
                        delimiter=last.delimiter + active_delim,
                        delimiter_shadow=prev_shadow + shadow_delim,
                    ))

            self._clear_buffers()
            return KeyDecision()

        # Regular character — mid-word evaluation from 3+ chars
        if not self._append_char(vk, self.shift_pressed, caps_lock, layout):
            self.clear_buffers_and_history()
            return KeyDecision()

        if len(self._buffer_active) >= 3:
            if layout == 'he' and self._is_all_shift_word(caps_lock):
                return KeyDecision()

            effective_layout, _target_layout, caps_fix = self._input_state(layout, caps_lock)
            should_switch, diff, is_colliding, is_ambiguous = self._evaluate(
                effective_layout, on_delimiter=False, is_ide=is_ide
            )
            if should_switch:
                self._consecutive_midword_hits += 1
                decisive = diff + self.evidence > self._threshold.delta + self._fast_margin
                effective_k = 1 if decisive else self._req_confirmations
                if self._consecutive_midword_hits >= effective_k:
                    plan = self._build_correction_plan(
                        layout=layout,
                        delimiter_char=None,
                        caps_fix=caps_fix,
                        delimiter_shift=False,
                    )
                    # Mid-word switch: update buffers to match the corrected text on screen.
                    if caps_fix:
                        self._buffer_active = self._buffer_shadow
                        self._buffer_shadow = shadow(self._buffer_active, 'he_to_en')
                    else:
                        self._buffer_active, self._buffer_shadow = self._buffer_shadow, self._buffer_active
                    self._consecutive_midword_hits = 0
                    self._letter_shift_history = [(i, False) for i in range(len(self._buffer_active))]
                    self._history.clear()
                    return KeyDecision(block=True, plan=plan)
            else:
                self._consecutive_midword_hits = 0

        return KeyDecision()

    def integrate_replayed_key(self, vk, shift, caps_lock, layout):
        """Fold a key queued during an in-flight correction back into the active word."""
        if vk in DELIMITER_VKS or (shift and vk in SHIFTED_DELIMITER_VKS):
            self._clear_buffers()
            return
        if self._append_char(vk, shift, caps_lock, layout):
            return
        if vk == VK_BACK:
            self._backspace_current_word()
        else:
            self._clear_buffers()
