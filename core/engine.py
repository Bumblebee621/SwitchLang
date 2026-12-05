"""
engine.py — Two-tier evaluation pipeline.

Tier 1: O(1) dictionary exclusion via shadow-collision hash set.
Tier 2: Quadgram probabilistic model scoring.
"""

import json
import os
import logging

logger = logging.getLogger(__name__)

# Mid-word evidence this far past delta switches on one keystroke instead of waiting for a
# second confirmation. Not tuned yet; evaluation/benchmark.py --fast-margin sweeps it.
FAST_SWITCH_MARGIN = 3.5


class EvaluationEngine:
    """Evaluates whether a layout switch should occur."""

    def __init__(self, en_model, he_model, collisions_path=None, storage_dir=None, 
                 enable_logging=True, en_so_model=None, model_mode='standard'):
        """Initialize with quadgram models and optional collision set.

        Args:
            en_model: QuadgramModel for Standard English.
            he_model: QuadgramModel for Hebrew.
            collisions_path: Path to collisions.json (shadow-collision set).
            storage_dir: Accepted for compatibility; decisions remain in memory.
            enable_logging: Enable operational diagnostics without typed text.
            en_so_model: Optional QuadgramModel for Stack Overflow English.
            model_mode: 'standard', 'smart', or 'technical'.
        """
        self.en_model = en_model
        self.he_model = he_model
        self.en_so_model = en_so_model
        self.model_mode = model_mode
        self.enable_logging = enable_logging

        self.collisions = set()
        if collisions_path and os.path.exists(collisions_path):
            with open(collisions_path, 'r', encoding='utf-8') as f:
                self.collisions = set(json.load(f))

    def set_model_mode(self, mode):
        """Switch between standard, smart, and technical model modes."""
        if mode in ('standard', 'smart', 'technical'):
            self.model_mode = mode
            logger.info(f"Model mode switched to: {mode}")
        else:
            logger.warning("Invalid model mode ignored")

    def set_enable_logging(self, enabled):
        """Retain the diagnostics setting without persisting evaluation text."""
        self.enable_logging = enabled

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
        """Run the full evaluation pipeline.

        Args:
            s_active: Characters typed in current layout.
            s_shadow: Same keystrokes mapped to alternate layout.
            delta: Current decision boundary threshold.
            current_layout: 'en' or 'he' — the currently active layout.
            on_delimiter: Whether this evaluation is triggered by a
                          word delimiter (space, enter, etc.).
            mode: Optional mode override ('standard' or 'technical').
            evidence: Switch evidence carried from previous words (see accumulate()).

        Returns:
            Tuple (should_switch: bool, score_diff: float, is_colliding: bool, is_ambiguous: bool).
            score_diff = score_shadow - score_active.
            is_colliding = True if the word is a known shadow collision.
            is_ambiguous = True if the score leans toward switching but didn't cross delta.
        """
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
            # Scoring as English
            score_active = self._score_text_en(eval_active, mode=mode)
            # Scoring as Hebrew (Shadow)
            score_shadow = self.he_model.score(eval_shadow)
        else:
            # Scoring as Hebrew
            score_active = self.he_model.score(eval_active)
            # Scoring as English (Shadow)
            score_shadow = self._score_text_en(eval_shadow, mode=mode)

        score_diff = score_shadow - score_active
        
        if is_colliding:
            should_switch = False
        else:
            total = score_diff + evidence
            should_switch = total > delta
            # Mark as ambiguous if it leans towards the target language
            # (total > 0) but hasn't crossed the current dynamic delta threshold.
            if not should_switch and total > 0:
                is_ambiguous = True

        return should_switch, score_diff, is_colliding, is_ambiguous

