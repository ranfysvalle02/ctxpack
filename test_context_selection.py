import unittest
from dataclasses import replace
from datetime import timedelta

import counter_demo
import demo


class ContextSelectionTests(unittest.TestCase):
    def setUp(self):
        self.embedder = demo.DeterministicHashEmbedder()
        self.scenarios = demo.build_scenarios()

    def ranked_docs(self, scenario):
        query = self.embedder.embed(scenario.query)
        docs = [demo.materialize(fact, self.embedder) for fact in scenario.facts]
        return sorted(
            docs,
            key=lambda doc: demo._cosine_similarity(query, doc["embedding"]),
            reverse=True,
        )

    def test_domain_schema_improves_aggregate_precision_and_recall(self):
        results = {
            strategy: []
            for strategy in ("shared", "temporal", "domain", "domain_plan")
        }
        for scenario in self.scenarios:
            docs = self.ranked_docs(scenario)
            as_of = demo.BASE_TIME + timedelta(days=scenario.eval_day)
            for strategy in results:
                selected = demo.select_context(docs, scenario, strategy, as_of, demo.TOP_K)
                results[strategy].append((selected, scenario.expected_ids))

        shared_precision, shared_recall, _ = demo.aggregate_counts(results["shared"])
        temporal_precision, temporal_recall, _ = demo.aggregate_counts(results["temporal"])
        domain_precision, domain_recall, _ = demo.aggregate_counts(results["domain"])
        plan_precision, plan_recall, plan_unexpected = demo.aggregate_counts(
            results["domain_plan"]
        )
        self.assertGreater(domain_precision, shared_precision)
        self.assertGreater(domain_precision, temporal_precision)
        self.assertGreater(domain_recall, shared_recall)
        self.assertGreater(domain_recall, temporal_recall)
        self.assertEqual(domain_recall, 1.0)
        self.assertEqual((plan_precision, plan_recall, plan_unexpected), (1.0, 1.0, 0))

    def test_scope_and_lifecycle_remove_wrong_context(self):
        scenario = self.scenarios[0]
        as_of = demo.BASE_TIME + timedelta(days=scenario.eval_day)
        docs = self.ranked_docs(scenario)
        temporal_ids = {
            doc["fact_id"] for doc in demo.select_context(docs, scenario, "temporal", as_of, 10)
        }
        domain_ids = {
            doc["fact_id"] for doc in demo.select_context(docs, scenario, "domain", as_of, 10)
        }
        self.assertIn("acme_dashboard", temporal_ids)
        self.assertNotIn("acme_dashboard", domain_ids)
        self.assertNotIn("acme_arr_rumor", domain_ids)
        self.assertNotIn("globex_deploy", domain_ids)
        self.assertNotIn("acme_marcus", domain_ids)

    def test_domain_policy_supports_point_in_time_selection(self):
        scenario = self.scenarios[0]
        before_replacement = demo.BASE_TIME + timedelta(days=20)
        docs = self.ranked_docs(scenario)
        selected_ids = {
            doc["fact_id"]
            for doc in demo.select_context(docs, scenario, "domain", before_replacement, 10)
        }
        self.assertIn("acme_marcus", selected_ids)
        self.assertNotIn("acme_dana", selected_ids)

    def test_domain_filters_expired_docs_before_applying_top_k(self):
        scenario = self.scenarios[0]
        as_of = demo.BASE_TIME + timedelta(days=scenario.eval_day)
        expired_fact = next(fact for fact in scenario.facts if fact.fact_id == "acme_dashboard")
        current_fact = next(fact for fact in scenario.facts if fact.fact_id == "acme_soc2")
        docs = [
            demo.materialize(expired_fact, self.embedder),
            demo.materialize(current_fact, self.embedder),
        ]
        selected = demo.select_context(docs, scenario, "domain", as_of, 1)
        self.assertEqual([doc["fact_id"] for doc in selected], ["acme_soc2"])

    def test_temporal_filters_superseded_docs_before_applying_top_k(self):
        scenario = self.scenarios[0]
        as_of = demo.BASE_TIME + timedelta(days=scenario.eval_day)
        old_fact = next(fact for fact in scenario.facts if fact.fact_id == "acme_marcus")
        current_fact = next(fact for fact in scenario.facts if fact.fact_id == "acme_dana")
        docs = [
            demo.materialize(old_fact, self.embedder),
            demo.materialize(current_fact, self.embedder),
        ]
        selected = demo.select_context(docs, scenario, "temporal", as_of, 1)
        self.assertEqual([doc["fact_id"] for doc in selected], ["acme_dana"])

    def test_domain_schema_rejects_noncanonical_slots(self):
        scenario = self.scenarios[0]
        as_of = demo.BASE_TIME + timedelta(days=scenario.eval_day)
        fact = next(fact for fact in scenario.facts if fact.fact_id == "acme_dana")
        doc = demo.materialize(fact, self.embedder)
        doc["slot_key"] = "role:invented"
        self.assertFalse(demo.domain_admits(doc, scenario, as_of))

    def test_query_plan_is_independent_of_expected_fact_ids(self):
        scenario = self.scenarios[0]
        as_of = demo.BASE_TIME + timedelta(days=scenario.eval_day)
        docs = self.ranked_docs(scenario)
        changed_labels = replace(scenario, expected_ids=frozenset({"not-a-fixture-fact"}))
        original_selection = demo.select_context(
            docs, scenario, "domain_plan", as_of, demo.TOP_K
        )
        changed_selection = demo.select_context(
            docs, changed_labels, "domain_plan", as_of, demo.TOP_K
        )
        self.assertEqual(
            [doc["fact_id"] for doc in original_selection],
            [doc["fact_id"] for doc in changed_selection],
        )

    def test_query_plan_rejects_slots_not_in_domain_schema(self):
        with self.assertRaises(ValueError):
            demo.ACCOUNT_PACK.validate_query_plan(
                demo.QueryPlan((("stakeholder_map", "role:invented"),))
            )

    def test_empty_actor_memory_and_missing_current_answer_are_explicit(self):
        scenario = next(
            scenario for scenario in self.scenarios
            if scenario.case_name == "Current worker concurrency"
        )
        as_of = demo.BASE_TIME + timedelta(days=scenario.eval_day)
        docs = self.ranked_docs(scenario)
        self.assertEqual(demo.select_context(docs, scenario, "actor", as_of, 10), [])
        temporal = demo.select_context(docs, scenario, "temporal", as_of, 10)
        domain = demo.select_context(docs, scenario, "domain", as_of, 10)
        self.assertIn("payments_worker_cap", {doc["fact_id"] for doc in temporal})
        self.assertNotIn("payments_worker_cap", {doc["fact_id"] for doc in domain})
        self.assertEqual(
            demo.unanswered_requirements(scenario, domain), ("current worker concurrency",)
        )
        current_worker = next(
            fact for fact in scenario.facts if fact.fact_id == "payments_worker_cap"
        )
        current_worker_doc = demo.materialize(current_worker, self.embedder)
        current_worker_doc["expires_at"] = None
        self.assertEqual(
            demo.unanswered_requirements(scenario, [current_worker_doc]), ()
        )

    def test_metrics_use_labeled_ids_not_text_substrings(self):
        scenario = self.scenarios[0]
        docs = self.ranked_docs(scenario)
        unrelated = dict(docs[0], fact="contains Dana Lin and SOC2 but is not a labeled fact")
        self.assertEqual(demo.counts([unrelated], scenario.expected_ids), (0.0, 0.0, 1))

    def test_metadata_only_counterexample_exactly_enumerates_answer_placements(self):
        metrics = counter_demo.enumerate_metadata_only_outcomes(10, 5)
        self.assertEqual(
            (
                metrics.answer_placements,
                metrics.selected_per_query,
                metrics.answer_hits,
                metrics.mean_precision,
                metrics.mean_recall,
                metrics.worst_case_recall,
            ),
            (10, 5, 5, 0.1, 0.5, 0.0),
        )

    def test_metadata_only_counterexample_rejects_invalid_sizes(self):
        for candidate_count, top_k in ((0, 1), (10, 0), (10, 11)):
            with self.subTest(candidate_count=candidate_count, top_k=top_k):
                with self.assertRaises(ValueError):
                    counter_demo.enumerate_metadata_only_outcomes(candidate_count, top_k)

    def test_atlas_render_does_not_embed_corpus_again(self):
        class CountingEmbedder:
            dimensions = 1
            label = "counting test embedder"

            def __init__(self):
                self.inputs = []

            def embed(self, text):
                self.inputs.append(text)
                return [1.0]

        class EmptyStore:
            def search(self, scenario, query_vector, strategy, top_k, as_of):
                return []

        scenarios = demo.build_scenarios()
        embedder = CountingEmbedder()
        demo.render(scenarios, embedder, tuple(EmptyStore() for _ in scenarios))
        self.assertEqual([scenario.query for scenario in scenarios], embedder.inputs)

    def test_suite_covers_three_domains_and_multiple_queries(self):
        packs = {}
        for scenario in self.scenarios:
            packs.setdefault(scenario.pack.pack_id, []).append(scenario)
        self.assertEqual(len(packs), 3)
        self.assertTrue(all(len(cases) == 3 for cases in packs.values()))
        self.assertTrue(all(len(cases[0].facts) >= 15 for cases in packs.values()))

    def test_domain_template_declares_distinct_scope_and_slots(self):
        packs = {scenario.pack.pack_id: scenario.pack for scenario in self.scenarios}
        account = packs[demo.ACCOUNT_PACK.pack_id]
        repository = packs[demo.REPOSITORY_PACK.pack_id]
        warehouse = packs[demo.WAREHOUSE_PACK.pack_id]
        self.assertEqual(account.required_scope_keys, ("tenant_id", "account_id"))
        self.assertEqual(repository.required_scope_keys, ("org_id", "repo_id"))
        self.assertEqual(warehouse.required_scope_keys, ("org_id", "warehouse_id"))
        self.assertIn("role:vp_infrastructure", account.topic_map()["stakeholder_map"].allowed_slots)
        self.assertIn("subsystem:rpc_auth", repository.topic_map()["architecture_decision"].allowed_slots)
        self.assertIn("zone:cycle_count", warehouse.topic_map()["inventory_control"].allowed_slots)


if __name__ == "__main__":
    unittest.main()
