import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from src.app.application import create_application
from src.app.motion import MotionClock
from src.app.widgets.brand import (
    DELETE_STEP_MS, TYPE_STEP_MS, TYPED_HOLD_MS, WORDMARK_LEAD, WORDMARK_REST, Wordmark,
    typewriter_state,
)
from src.app.widgets.intro import EXIT_START_MS, INTRO_MS, backdrop_opacity, tape_progress


class TypewriterTests(unittest.TestCase):
    length = len(WORDMARK_LEAD + WORDMARK_REST)

    def test_types_one_character_at_a_time_then_holds_the_full_word(self):
        self.assertEqual(typewriter_state(0, self.length), (1, True))
        self.assertEqual(typewriter_state(TYPE_STEP_MS*3 + 1, self.length), (4, True))
        typed = self.length*TYPE_STEP_MS
        self.assertEqual(typewriter_state(typed + TYPED_HOLD_MS/2, self.length)[0], self.length)

    def test_erases_back_to_empty_and_loops(self):
        typed = self.length*TYPE_STEP_MS
        erased = typed + TYPED_HOLD_MS + self.length*DELETE_STEP_MS
        self.assertLess(typewriter_state(typed + TYPED_HOLD_MS + DELETE_STEP_MS*2, self.length)[0],
                        self.length)
        self.assertEqual(typewriter_state(erased + 10, self.length)[0], 0)

    def test_reduced_motion_shows_the_whole_name(self):
        create_application([])
        clock = MotionClock()
        mark = Wordmark(clock)
        clock.set_reduced(True)
        self.assertEqual(mark.visible_text(), WORDMARK_LEAD + WORDMARK_REST)
        self.assertEqual(mark.accessibleName(), "RidgeRevive")


class IntroTimelineTests(unittest.TestCase):
    def test_tape_enters_then_leaves_and_backdrop_clears(self):
        enter, leave = tape_progress(EXIT_START_MS - 1, 0)
        self.assertEqual((enter, leave), (1, 0))
        self.assertEqual(tape_progress(INTRO_MS, 0)[1], 1)
        self.assertGreater(backdrop_opacity(800), .99)
        self.assertEqual(backdrop_opacity(INTRO_MS), 0)


if __name__ == "__main__":
    unittest.main()
