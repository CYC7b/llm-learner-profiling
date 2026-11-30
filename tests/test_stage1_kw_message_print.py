"""Ticket33: stage1_kw_mechanical is printed into LLM user messages only."""
import unittest

from learner_profiling.dynamic_fixtures import (
    CATALOGUE_W1, CH2, CH3, W1_ID, W1_START, W1_END, evidence, history, problem,
    request,
)
from learner_profiling.dynamic_runner import messages_for, stage1_kw_mechanical
from learner_profiling.dynamic_synthetic import PROMPT
from learner_profiling.io import loads


def _single_error_request():
    observed = evidence(problems=[
        problem("p1", "2026-01-05T09:30:00Z", "Pm_1", False, "2", [CH2]),
    ])
    return request(1, observed, CATALOGUE_W1, condition_id="dynamic_llm",
                   update_mode="initial")


def _two_error_request():
    observed = evidence(problems=[
        problem("p1", "2026-01-05T09:30:00Z", "Pm_1", False, "2", [CH2]),
        problem("p2", "2026-01-05T09:45:00Z", "Pm_2", False, "2", [CH2]),
    ])
    return request(1, observed, CATALOGUE_W1, condition_id="dynamic_llm",
                   update_mode="initial")


class Stage1KwMessagePrintTest(unittest.TestCase):
    def test_single_error_embeds_empty_candidates_and_that_single(self):
        req = _single_error_request()
        self.assertIn("policy_note", stage1_kw_mechanical(req))
        messages = messages_for(req, PROMPT)
        self.assertEqual(messages[0]["role"], "system")
        body = loads(messages[-1]["content"])
        mech = body["stage1_kw_mechanical"]
        self.assertEqual(mech["candidates"], [])
        self.assertEqual(len(mech["singles"]), 1)
        self.assertEqual(mech["singles"][0]["item_id"], CH2)
        self.assertEqual(mech["candidate_decision_options"], ["kept", "refined"])
        # Durable request object must stay schema-clean.
        self.assertNotIn("stage1_kw_mechanical", req)

    def test_two_errors_produce_a_candidate(self):
        req = _two_error_request()
        mech = stage1_kw_mechanical(req)
        self.assertEqual([row["item_id"] for row in mech["candidates"]], [CH2])
        self.assertEqual(mech["singles"], [])
        messages = messages_for(req, PROMPT)
        body = loads(messages[-1]["content"])
        self.assertEqual(body["stage1_kw_mechanical"]["candidates"][0]["item_id"], CH2)

    def test_stage1_rules_skips_augmentation(self):
        req = _single_error_request()
        req["condition_id"] = "stage1_rules"
        messages = messages_for(req, PROMPT)
        self.assertEqual(len(messages), 1)
        body = loads(messages[-1]["content"])
        self.assertNotIn("stage1_kw_mechanical", body)

    def test_history_singles_from_prior_window(self):
        # W1: one single error on CH3 (not a candidate). W2: one new error on CH2.
        w1_obs = evidence(problems=[
            problem("p1", "2026-01-05T09:30:00Z", "Pm_1", False, "3", [CH3]),
        ])
        w2_obs = evidence(problems=[
            problem("p21", "2026-01-13T09:30:00Z", "Pm_21", False, "2", [CH2]),
        ])
        ledger = history(W1_ID, W1_START, W1_END, w1_obs)
        req = request(2, w2_obs, CATALOGUE_W1, condition_id="dynamic_llm",
                      update_mode="state_inheritance", ledger=ledger)
        mech = stage1_kw_mechanical(req)
        self.assertEqual(mech["candidates"], [])
        self.assertEqual(mech["singles"][0]["item_id"], CH2)
        self.assertEqual(mech["history_singles"][0]["item_id"], CH3)
        messages = messages_for(req, PROMPT)
        body = loads(messages[-1]["content"])
        self.assertEqual(body["stage1_kw_mechanical"]["history_singles"][0]["item_id"], CH3)


if __name__ == "__main__":
    unittest.main()
