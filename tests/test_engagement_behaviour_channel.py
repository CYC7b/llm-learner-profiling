"""Rubric 2w v2: the behaviour channel and Stage 1 engagement thresholds."""
import unittest

from learner_profiling.annotation import stage1_engagement
from learner_profiling.engagement_policy import (
    BEHAVIOUR_CEILING, TWO_WEEK_POLICY_VERSION, behaviour_levels, behaviour_volume,
    admissible_levels, two_week_levels,
)

ORDER = ("very_low", "low", "moderate", "high", "very_high")


def window(texts=(), problems=0, days=1, seconds=0.0):
    """A minimal record: `problems` distinct problems spread over `days` UTC dates."""
    text_events = [{"event_id": f"t{n}", "event_time": f"2020-05-0{1 + n % days}T10:00:00Z",
                    "event_type": "comment", "text": body, "usable_text": True}
                   for n, body in enumerate(texts)]
    attempts = [{"event_id": f"p{n}", "problem_id": f"Pm_{n}",
                 "event_time": f"2020-05-0{1 + n % days}T11:00:00Z", "is_correct": 1,
                 "attempts": 1, "concept_ids": [], "source_event_key": f"k{n}"}
                for n in range(problems)]
    videos = ([{"event_id": "v0", "event_time": "2020-05-01T12:00:00Z",
                "watched_seconds": seconds}] if seconds else [])
    return {"observed_evidence": {"text_events": text_events,
                                  "problem_attempt_events": attempts,
                                  "video_view_events": videos}}


class BehaviourChannelTest(unittest.TestCase):
    def test_only_an_empty_week_is_unobserved(self):
        self.assertEqual(behaviour_levels(window()), ["insufficient_evidence"])
        for problems in (1, 5, 20, 193):
            with self.subTest(problems=problems):
                self.assertNotIn("insufficient_evidence",
                                 behaviour_levels(window(problems=problems)))

    def test_volume_bands_reuse_the_mastery_floor_and_the_cohort_quartile(self):
        self.assertEqual(behaviour_volume(4, 0), "minimal")
        self.assertEqual(behaviour_volume(5, 0), "some")
        self.assertEqual(behaviour_volume(0, 300), "some")
        self.assertEqual(behaviour_volume(19, 0), "some")
        self.assertEqual(behaviour_volume(20, 0), "substantial")
        self.assertEqual(behaviour_volume(0, 1200), "substantial")

    def test_days_carry_the_band_and_volume_only_lifts_it(self):
        self.assertEqual(behaviour_levels(window(problems=2)), ["very_low"])
        self.assertEqual(behaviour_levels(window(problems=8, days=1)), ["low"])
        self.assertEqual(behaviour_levels(window(problems=8, days=2)), ["low"])
        self.assertEqual(behaviour_levels(window(problems=8, days=3)), ["moderate"])
        # Substantial volume lifts B=2 but never a single day.
        self.assertEqual(behaviour_levels(window(problems=120, days=1)), ["low"])
        self.assertEqual(behaviour_levels(window(problems=120, days=2)), ["moderate"])

    def test_the_channel_never_exceeds_its_ceiling(self):
        for problems in (20, 100, 193):
            for days in (2, 3, 5, 7):
                with self.subTest(problems=problems, days=days):
                    levels = behaviour_levels(window(problems=problems, days=days))
                    self.assertLessEqual(ORDER.index(max(levels, key=ORDER.index)),
                                         ORDER.index(BEHAVIOUR_CEILING))

    def test_substantive_text_hands_the_week_back_to_the_text_channel(self):
        substantive = "a fully substantive comment about the course material"
        self.assertEqual(
            stage1_engagement(window(texts=[substantive], problems=6, days=1))["channel"], "text")
        self.assertEqual(stage1_engagement(window(problems=6, days=1))["channel"], "behaviour")
        # One short comment leaves S=0, so it may not change the band any more.
        short = window(texts=["ok"], problems=100, days=6)
        silent = window(problems=100, days=6)
        self.assertEqual(two_week_levels(short), two_week_levels(silent))


class TextMonotonicityTest(unittest.TestCase):
    def test_three_texts_keep_moderate_across_three_to_seven_active_days(self):
        texts = [f"Course-specific observation number {n}" for n in range(3)]
        for days in range(3, 8):
            with self.subTest(days=days):
                record = window(texts=texts, problems=7, days=days)
                self.assertEqual(stage1_engagement(record)["baseline_levels"], ["moderate"])

    def test_interaction_can_add_high_without_reopening_low(self):
        texts = [f"Course-specific observation number {n}" for n in range(3)]
        for days in range(5, 8):
            for channel in ("reply", "video"):
                with self.subTest(days=days, channel=channel):
                    record = window(texts=texts, problems=7, days=days,
                                    seconds=10 if channel == "video" else 0)
                    if channel == "reply":
                        record["observed_evidence"]["text_events"][0]["event_type"] = "reply"
                    self.assertEqual(two_week_levels(record), ["moderate", "high"])

    def test_more_active_days_never_lower_either_admissible_endpoint(self):
        # Hold event count, text length and interaction fixed; only spread the
        # same evidence over more days. This catches holes outside S=3 as well.
        for s in range(1, 14):
            for length in (60, 500):
                for reply in (False, True):
                    texts = [f"{n:03d}" + "x" * (length - 3) for n in range(s)]
                    previous = (-1, -1)
                    for days in range(1, 8):
                        record = window(texts=texts, problems=7, days=days)
                        if reply:
                            record["observed_evidence"]["text_events"][0]["event_type"] = "reply"
                        levels = two_week_levels(record)
                        endpoints = (ORDER.index(levels[0]), ORDER.index(levels[-1]))
                        with self.subTest(s=s, length=length, reply=reply, days=days):
                            self.assertGreaterEqual(endpoints[0], previous[0])
                            self.assertGreaterEqual(endpoints[1], previous[1])
                        previous = endpoints

    def test_higher_tiers_and_the_two_day_exception_keep_priority(self):
        for days, s, expected in [(2, 4, ["moderate"]), (3, 6, ["high"]),
                                  (5, 4, ["high"]), (5, 12, ["very_high"])]:
            record = window(texts=[f"Course-specific observation number {n}" for n in range(s)],
                            problems=7, days=days)
            self.assertEqual(two_week_levels(record), expected)

    def test_two_day_window_admits_high_at_eleven_texts_inclusively(self):
        for s, expected in [(4, ["moderate"]), (10, ["moderate"]),
                            (11, ["moderate", "high"]), (12, ["moderate", "high"]),
                            (30, ["moderate", "high"])]:
            with self.subTest(s=s):
                record = window(texts=[f"Course-specific observation number {n}" for n in range(s)],
                                problems=7, days=2)
                self.assertEqual(stage1_engagement(record)["baseline_levels"], expected)
                self.assertEqual(admissible_levels(record, set()), ["moderate"])

    def test_two_day_high_option_does_not_require_length_or_interaction(self):
        for length in (20, 500):
            for channel in ("none", "reply", "video"):
                with self.subTest(length=length, channel=channel):
                    record = window(texts=[f"{n:03d}" + "x" * (length - 3) for n in range(11)],
                                    days=2, seconds=10 if channel == "video" else 0)
                    if channel == "reply":
                        record["observed_evidence"]["text_events"][0]["event_type"] = "reply"
                    self.assertEqual(two_week_levels(record), ["moderate", "high"])

    def test_archived_single_window_policy_keeps_its_original_decision(self):
        record = window(texts=[f"Course-specific observation number {n}" for n in range(3)],
                        problems=7, days=5)
        self.assertEqual(admissible_levels(record, set()), ["low", "moderate"])
        self.assertEqual(two_week_levels(record), ["moderate"])


if __name__ == "__main__":
    unittest.main()
