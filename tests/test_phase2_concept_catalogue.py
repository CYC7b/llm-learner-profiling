"""Ticket 24: course concept catalogue, stable identity and timepoint visibility."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from learner_profiling.concept_catalogue import (
    CATALOGUE_VERSION, build_catalogue, material_view, normalize_title,
)
from learner_profiling.dynamic_contracts import check_catalogue, validate_record
from learner_profiling.io import read_json, read_jsonl, write_json, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "data/mooccubex_concept_catalogue_v1"
W1_START, W1_END = "2026-01-05T00:00:00Z", "2026-01-12T00:00:00Z"
W2_START, W2_END = "2026-01-12T00:00:00Z", "2026-01-19T00:00:00Z"
COURSE_JSON = [
    {"id": "C_1", "name": "Course One", "resource": [
        {"titles": ["Module A", None, "Module A"], "resource_id": "V_9", "chapter": "1"},
        {"titles": ["Module A", None, "Limits"], "resource_id": "V_1", "chapter": "1.1"},
        {"titles": ["Module A", None, "Limits习题"], "resource_id": "Ex_1", "chapter": "1.1"},
        {"titles": ["Module A", None, "Continuity"], "resource_id": "Ex_2", "chapter": "1.1"},
        {"titles": ["Module A", None, "Series"], "resource_id": "Ex_3", "chapter": "1.2"},
    ]},
    {"id": "C_2", "name": "Course Two", "resource": [
        {"titles": ["Module Z", None, "Limits"], "resource_id": "Ex_9", "chapter": "1.1"},
    ]},
]
CONCEPT_PROBLEM = [("K_series_math", "Pm_3"), ("K_series_math", "Pm_3"), ("K_series_math", "Pm_7")]
CONCEPT_JSON = [{"id": "K_series_math", "name": "series", "context": []}]


def problem(event_id, problem_id, exercise_id=None, location=None, correct=1, content="A task."):
    metadata = {} if exercise_id is None else {
        "content": content, "exercise_id": exercise_id, "language": "en",
        "location": location, "title": "Homework"}
    return {"event_id": event_id, "event_time": W1_START, "problem_id": problem_id,
            "is_correct": correct, "attempts": 3, "score": 1.0, "concept_ids": [],
            "problem_metadata": metadata}


def window(window_id, course_id, start, end, problems, learner="U_1"):
    return {"window_id": window_id,
            "profile_scope": {"learner_id": learner, "course_id": course_id, "window_index": 0,
                              "window_start": start, "window_end": end},
            "observed_evidence": {
                "text_events": [{"event_id": "t1", "event_type": "comment", "event_time": start,
                                 "text": "A comment.", "concept_ids": [], "character_count": 10,
                                 "usable_text": True}],
                "problem_attempt_events": problems, "video_view_events": []},
            "deterministic_statistics": {"current_window": {"problem_accuracy": 0.5}},
            "is_empty_window": False, "previous_window_id": None}


def sequence(sequence_id, course_id, learner):
    return {"sequence_id": sequence_id, "learner_id": learner, "course_id": course_id,
            "anchor_window_id": f"{learner}__{course_id}__w001", "anchor_update_index": 1,
            "selection_direction": "forward_nonempty", "empty_neighbor": None,
            "w1_window_id": f"{learner}__{course_id}__w001", "w1_window_start": W1_START,
            "w1_window_end": W1_END,
            "w2_window_id": f"{learner}__{course_id}__w002", "w2_window_start": W2_START,
            "w2_window_end": W2_END}


def synthetic_source(directory, evidence=None, course_json=None):
    """A miniature MOOCCubeX plus a two-sequence cohort, written under `directory`."""
    root = Path(directory)
    source = root / "MOOCCubeX"
    source.mkdir(parents=True, exist_ok=True)
    (source / "course.json").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in (course_json or COURSE_JSON)),
        encoding="utf-8")
    (source / "concept-problem.txt").write_text(
        "".join(f"{concept}\t{item}\n" for concept, item in CONCEPT_PROBLEM), encoding="utf-8")
    (source / "concept.json").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in CONCEPT_JSON),
        encoding="utf-8")
    cohort = [sequence("DY001", "C_1", "U_1"), sequence("DY002", "C_2", "U_2")]
    write_jsonl(root / "cohort.jsonl", cohort)
    write_jsonl(root / "evidence.jsonl", evidence if evidence is not None else default_evidence())
    return {"cohort_path": root / "cohort.jsonl", "evidence_path": root / "evidence.jsonl",
            "source_path": source}


def default_evidence():
    return [
        window("U_1__C_1__w001", "C_1", W1_START, W1_END, [
            problem("p1", "Pm_1", "Ex_1", "1.1", correct=0),
            problem("p9", "Pm_9"),
        ]),
        window("U_1__C_1__w002", "C_1", W2_START, W2_END, [
            problem("p2", "Pm_2", "Ex_2", "1.1", correct=1),
            problem("p3", "Pm_3", "Ex_3", "1.2", correct=0),
        ]),
        window("U_2__C_2__w001", "C_2", W1_START, W1_END, [
            problem("p4", "Pm_4", "Ex_9", "1.1", correct=1)], learner="U_2"),
        window("U_2__C_2__w002", "C_2", W2_START, W2_END, [
            problem("p5", "Pm_5", "Ex_9", "1.1", correct=0)], learner="U_2"),
    ]


def build(directory, evidence=None, course_json=None):
    paths = synthetic_source(directory, evidence, course_json)
    output = Path(directory) / "catalogue"
    summary = build_catalogue(output=output, **paths)
    snapshots = {row["annotation_item"]: row for row in read_jsonl(output / "catalogue_snapshots.jsonl")}
    return summary, snapshots, output


def items(snapshot):
    return {item["item_id"]: item for item in snapshot["catalogue"]["items"]}


class MaterialViewTests(unittest.TestCase):
    def test_learner_outcomes_never_reach_the_catalogue_layer(self):
        row = window("U_1__C_1__w001", "C_1", W1_START, W1_END,
                     [problem("p1", "Pm_1", "Ex_1", "1.1", correct=0)])
        view = material_view(row)
        serialised = json.dumps(view)
        for field in ("is_correct", "score", "attempts", "text_events", "video_view_events"):
            self.assertNotIn(field, serialised)
        self.assertEqual(view["problems"][0],
                         {"problem_id": "Pm_1", "location": "1.1", "exercise_id": "Ex_1",
                          "title": "Homework", "has_content": True})

    def test_one_topic_has_one_normalized_form(self):
        for surface in ("Limits", "Limits习题", "Limits测试题", "Limits自测题", "Limits 2"):
            with self.subTest(surface=surface):
                self.assertEqual(normalize_title(surface), "Limits")
        self.assertEqual(normalize_title("习题"), "习题")
        self.assertEqual(normalize_title("Continuity"), "Continuity")


class IdentityTests(unittest.TestCase):
    def test_one_frozen_identity_per_topic_and_no_merge_across_courses(self):
        with tempfile.TemporaryDirectory() as directory:
            _, snapshots, _ = build(directory)
            one = items(snapshots["DY001_W1"])["ch:C_1:1.1"]
            self.assertEqual(one["label_text"], "Limits")
            self.assertEqual(one["aliases"], ["Limits习题"])
            two = items(snapshots["DY002_W1"])["ch:C_2:1.1"]
            self.assertEqual(two["label_text"], "Limits")
            self.assertNotEqual(one["item_id"], two["item_id"])
            self.assertNotIn("ch:C_2:1.1", items(snapshots["DY001_W2"]))
            self.assertNotIn("ch:C_1:1.1", items(snapshots["DY002_W2"]))

    def test_a_real_chapter_with_no_finer_candidate_keeps_chapter_level(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, snapshots, _ = build(directory)
            course_two = items(snapshots["DY002_W2"])
            self.assertEqual({item["granularity"] for item in course_two.values()}, {"chapter"})
            self.assertIn("ch:C_2:1.1", course_two)
            self.assertEqual(snapshots["DY002_W2"]["catalogue"]["proposals"], [])
            self.assertGreaterEqual(summary["observed_chapters_without_a_finer_identity"], 1)

    def test_a_missing_chapter_is_never_clustered_into_a_shared_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            evidence = default_evidence()
            evidence[0]["observed_evidence"]["problem_attempt_events"].append(
                problem("p10", "Pm_10"))
            summary, snapshots, output = build(directory, evidence=evidence)
            unmapped = read_jsonl(output / "unmapped_problems.jsonl")
            self.assertEqual({row["problem_id"] for row in unmapped}, {"Pm_9", "Pm_10"})
            for row in unmapped:
                self.assertIsNone(row["chapter_item_id"])
                self.assertEqual(row["concept_item_ids"], [])
                self.assertFalse(row["mappable"])
            serialised = json.dumps(snapshots["DY001_W1"], ensure_ascii=False)
            self.assertNotIn("__unmapped__", serialised)
            self.assertEqual(summary["gaps_by_distinct_problem"]
                             ["problem_without_material_for_mapping"], 2)

    def test_a_distinct_co_located_topic_becomes_a_non_canonical_proposal(self):
        with tempfile.TemporaryDirectory() as directory:
            _, snapshots, _ = build(directory)
            proposals = snapshots["DY001_W1"]["catalogue"]["proposals"]
            self.assertEqual([row["proposed_label_text"] for row in proposals], ["Continuity"])
            self.assertEqual(proposals[0]["source_chapter_ids"], ["ch:C_1:1.1"])
            self.assertFalse(proposals[0]["canonical"])
            self.assertNotIn(proposals[0]["proposal_id"], items(snapshots["DY001_W1"]))

    def test_parent_chapters_are_only_real_outline_prefixes(self):
        with tempfile.TemporaryDirectory() as directory:
            _, snapshots, _ = build(directory)
            first = items(snapshots["DY001_W1"])
            self.assertEqual(first["ch:C_1:1.1"]["parent_item_ids"], ["ch:C_1:1"])
            self.assertEqual(first["ch:C_1:1"]["parent_item_ids"], [])
            self.assertIn("ch:C_1:1", first, "an ancestor a child points at must be present")


class VisibilityTests(unittest.TestCase):
    def test_later_material_never_changes_the_earlier_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            _, both, _ = build(directory)
            with tempfile.TemporaryDirectory() as trimmed:
                evidence = [row for row in default_evidence()
                            if not row["window_id"].endswith("w002")]
                for row in default_evidence():
                    if row["window_id"].endswith("w002"):
                        empty = copy.deepcopy(row)
                        empty["observed_evidence"]["problem_attempt_events"] = []
                        evidence.append(empty)
                _, w1_only, _ = build(trimmed, evidence=evidence)
            self.assertEqual(both["DY001_W1"]["catalogue"], w1_only["DY001_W1"]["catalogue"])

    def test_the_second_week_may_add_but_the_first_stays_a_subset(self):
        with tempfile.TemporaryDirectory() as directory:
            _, snapshots, _ = build(directory)
            first, second = items(snapshots["DY001_W1"]), items(snapshots["DY001_W2"])
            self.assertLess(set(first), set(second))
            self.assertNotIn("ch:C_1:1.2", first)
            self.assertIn("ch:C_1:1.2", second)
            self.assertNotIn("cn:C_1:series_math", first)
            self.assertIn("cn:C_1:series_math", second)

    def test_a_concept_only_lists_chapters_the_timepoint_can_see(self):
        with tempfile.TemporaryDirectory() as directory:
            evidence = default_evidence()
            evidence[0]["observed_evidence"]["problem_attempt_events"].append(
                problem("p7", "Pm_7", "Ex_1", "1.1", correct=0))
            _, snapshots, _ = build(directory, evidence=evidence)
            first = items(snapshots["DY001_W1"])["cn:C_1:series_math"]
            second = items(snapshots["DY001_W2"])["cn:C_1:series_math"]
            self.assertEqual(first["source_chapter_ids"], ["ch:C_1:1.1"])
            self.assertEqual(second["source_chapter_ids"], ["ch:C_1:1.1", "ch:C_1:1.2"])
            self.assertEqual(first["parent_item_ids"], ["ch:C_1:1.1"])

    def test_the_master_snapshot_cannot_be_handed_to_an_earlier_request(self):
        with tempfile.TemporaryDirectory() as directory:
            _, snapshots, output = build(directory)
            master = {row["course_id"]: row for row in read_jsonl(output / "catalogue_master.jsonl")}
            self.assertEqual(master["C_1"]["as_of_time"], W2_END)
            self.assertGreater(master["C_1"]["as_of_time"], snapshots["DY001_W1"]["as_of_time"])


class OutcomeIndependenceTests(unittest.TestCase):
    def test_changing_answers_or_gold_leaves_the_catalogue_byte_identical(self):
        with tempfile.TemporaryDirectory() as directory:
            _, snapshots, output = build(directory)
            before = (output / "catalogue_snapshots.jsonl").read_bytes()
            master = (output / "catalogue_master.jsonl").read_bytes()
        flipped = default_evidence()
        for row in flipped:
            for event in row["observed_evidence"]["problem_attempt_events"]:
                event["is_correct"] = 1 - event["is_correct"]
                event["attempts"] = 47
                event["score"] = None
            row["deterministic_statistics"]["current_window"]["problem_accuracy"] = 1.0
            row["knowledge_weakness"] = {"status": "identified", "weaknesses": ["ch:C_1:1.1"]}
        with tempfile.TemporaryDirectory() as directory:
            _, after_snapshots, output = build(directory, evidence=flipped)
            self.assertEqual((output / "catalogue_snapshots.jsonl").read_bytes(), before)
            self.assertEqual((output / "catalogue_master.jsonl").read_bytes(), master)
        self.assertEqual(snapshots.keys(), after_snapshots.keys())

    def test_two_builds_of_the_same_inputs_agree(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            _, _, one = build(first)
            _, _, two = build(second)
            for name in ("catalogue_snapshots.jsonl", "catalogue_master.jsonl",
                         "problem_mapping.jsonl", "unmapped_problems.jsonl"):
                with self.subTest(artefact=name):
                    self.assertEqual((one / name).read_bytes(), (two / name).read_bytes())


class FrozenArtefactTests(unittest.TestCase):
    """The frozen catalogue for the active two-week cohort."""

    def setUp(self):
        if not FROZEN.is_dir():
            self.skipTest(f"{FROZEN} has not been built")
        self.manifest = read_json(FROZEN / "manifest.json")

    def test_every_committed_catalogue_is_contract_clean(self):
        snapshots = read_jsonl(FROZEN / "catalogue_snapshots.jsonl")
        expected = self.manifest["planned_timepoints"]
        self.assertGreater(expected, 0)
        self.assertEqual(len(snapshots), expected)
        self.assertEqual(len({row["annotation_item"] for row in snapshots}), expected)
        for row in snapshots:
            with self.subTest(timepoint=row["annotation_item"]):
                catalogue = row["catalogue"]
                self.assertEqual(validate_record(catalogue, "catalogue"), [])
                self.assertEqual(check_catalogue(catalogue, row["course_id"]), [])
                self.assertEqual(catalogue["as_of_time"], row["as_of_time"])
                self.assertEqual(catalogue["catalogue_version"],
                                 f"{CATALOGUE_VERSION}:{row['course_id']}")

    def test_visibility_holds_across_the_frozen_cohort(self):
        snapshots = {}
        for row in read_jsonl(FROZEN / "catalogue_snapshots.jsonl"):
            snapshots.setdefault(row["sequence_id"], {})[row["update_index"]] = row
        self.assertEqual(len(snapshots), self.manifest["sequences"])
        for sequence_id, pair in snapshots.items():
            with self.subTest(sequence=sequence_id):
                first = {item["item_id"] for item in pair[1]["catalogue"]["items"]}
                second = {item["item_id"] for item in pair[2]["catalogue"]["items"]}
                self.assertLessEqual(first, second)
                self.assertLess(pair[1]["as_of_time"], pair[2]["as_of_time"])

    def test_the_manifest_discloses_the_concept_coverage_gap(self):
        self.assertGreater(self.manifest["courses"], 0)
        self.assertEqual(self.manifest["written_snapshots"], self.manifest["planned_timepoints"])
        self.assertEqual(self.manifest["items_by_granularity"].get("skill_cluster", 0), 0)
        mapped = self.manifest["problems_mapped_to_a_chapter"]
        linked = self.manifest["problems_with_concept_relation"]
        self.assertGreater(mapped, linked * 100)
        self.assertGreater(self.manifest["observed_chapters_without_a_finer_identity"],
                           0.9 * self.manifest["observed_chapters"])
        self.assertTrue(any("concept relations cover" in line
                            for line in self.manifest["limitations"]))

    def test_no_learner_outcome_leaks_into_the_committed_catalogue(self):
        forbidden = {"is_correct", "score", "attempts", "problem_accuracy", "knowledge_weakness",
                     "weaknesses", "engagement", "mastery", "annotator_id", "rationale",
                     "review_status", "text_events", "video_view_events"}

        def keys(value):
            if isinstance(value, dict):
                return set(value) | {key for item in value.values() for key in keys(item)}
            if isinstance(value, list):
                return {key for item in value for key in keys(item)}
            return set()

        for name in ("catalogue_snapshots.jsonl", "catalogue_master.jsonl",
                     "problem_mapping.jsonl", "unmapped_problems.jsonl"):
            found = keys(read_jsonl(FROZEN / name))
            with self.subTest(artefact=name):
                self.assertEqual(found & forbidden, set())

    def test_unmapped_problems_are_listed_and_never_merged(self):
        unmapped = read_jsonl(FROZEN / "unmapped_problems.jsonl")
        self.assertEqual(len(unmapped), self.manifest["problems_without_any_mapping"])
        self.assertEqual(len({row["problem_id"] for row in unmapped}), len(unmapped))
        for row in unmapped[:200]:
            self.assertIsNone(row["chapter_item_id"])
            self.assertEqual(row["concept_item_ids"], [])


if __name__ == "__main__":
    unittest.main()
