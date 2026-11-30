"""Catalogue projection echo onto active items before schema/semantic checks."""
import unittest

from learner_profiling.dynamic_evaluation import fill_catalogue_projection


CATALOGUE = {
    "items": [
        {"item_id": "ch:C_900001:1", "granularity": "chapter",
         "parent_item_ids": [], "source_chapter_ids": []},
        {"item_id": "cn:C_900001:unit_fraction", "granularity": "concept",
         "parent_item_ids": ["ch:C_900001:1"],
         "source_chapter_ids": ["ch:C_900001:1"]},
    ]
}


def _profile(items):
    return {"knowledge_weakness": {"active_items": items}}


class CatalogueProjectionFillTests(unittest.TestCase):
    def test_chapter_gets_self_source_chapters(self):
        profile = _profile([{
            "item_id": "ch:C_900001:1",
            "source_chapter_ids": [],
            "lineage": {"refined_from": [], "parent_item_ids": []},
        }])
        out = fill_catalogue_projection(profile, CATALOGUE)
        item = out["knowledge_weakness"]["active_items"][0]
        self.assertEqual(item["source_chapter_ids"], ["ch:C_900001:1"])
        self.assertEqual(item["lineage"]["parent_item_ids"], [])

    def test_concept_gets_catalogue_parents_and_chapters(self):
        profile = _profile([{
            "item_id": "cn:C_900001:unit_fraction",
            "source_chapter_ids": [],
            "lineage": {"refined_from": ["ch:C_900001:1"], "parent_item_ids": []},
        }])
        out = fill_catalogue_projection(profile, CATALOGUE)
        item = out["knowledge_weakness"]["active_items"][0]
        self.assertEqual(item["source_chapter_ids"], ["ch:C_900001:1"])
        self.assertEqual(item["lineage"]["parent_item_ids"], ["ch:C_900001:1"])
        # refined_from is educational — left alone
        self.assertEqual(item["lineage"]["refined_from"], ["ch:C_900001:1"])

    def test_unknown_item_untouched(self):
        profile = _profile([{
            "item_id": "ch:UNKNOWN:9",
            "source_chapter_ids": [],
            "lineage": {"refined_from": [], "parent_item_ids": []},
        }])
        out = fill_catalogue_projection(profile, CATALOGUE)
        self.assertIs(out, profile)


if __name__ == "__main__":
    unittest.main()
