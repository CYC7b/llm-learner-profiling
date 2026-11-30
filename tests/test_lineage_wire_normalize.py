"""Wire-format coercion for lineage arrays before schema validation."""
import unittest

from learner_profiling.dynamic_evaluation import normalize_lineage_arrays


def _minimal_profile(refined_from, parent_item_ids=None):
    return {
        "knowledge_weakness": {
            "active_items": [{
                "item_id": "cn:C_900001:unit_fraction",
                "lineage": {
                    "refined_from": refined_from,
                    "parent_item_ids": [] if parent_item_ids is None else parent_item_ids,
                },
            }]
        }
    }


class LineageWireNormalizeTests(unittest.TestCase):
    def test_null_becomes_empty_array(self):
        profile = normalize_lineage_arrays(_minimal_profile(None))
        self.assertEqual(
            profile["knowledge_weakness"]["active_items"][0]["lineage"]["refined_from"],
            [],
        )

    def test_string_becomes_singleton_array(self):
        profile = normalize_lineage_arrays(_minimal_profile("ch:C_900001:1"))
        self.assertEqual(
            profile["knowledge_weakness"]["active_items"][0]["lineage"]["refined_from"],
            ["ch:C_900001:1"],
        )

    def test_array_unchanged(self):
        original = _minimal_profile(["ch:C_900001:1"])
        profile = normalize_lineage_arrays(original)
        self.assertIs(profile, original)

    def test_parent_null_and_string(self):
        raw = _minimal_profile([])
        raw["knowledge_weakness"]["active_items"][0]["lineage"]["parent_item_ids"] = None
        profile = normalize_lineage_arrays(raw)
        self.assertEqual(
            profile["knowledge_weakness"]["active_items"][0]["lineage"]["parent_item_ids"],
            [],
        )
        raw2 = _minimal_profile([])
        raw2["knowledge_weakness"]["active_items"][0]["lineage"]["parent_item_ids"] = "ch:C_900001:1"
        profile2 = normalize_lineage_arrays(raw2)
        self.assertEqual(
            profile2["knowledge_weakness"]["active_items"][0]["lineage"]["parent_item_ids"],
            ["ch:C_900001:1"],
        )


if __name__ == "__main__":
    unittest.main()
