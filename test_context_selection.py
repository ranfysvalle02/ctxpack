import unittest
from datetime import timedelta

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

    def test_domain_schema_improves_account_precision_without_losing_recall(self):
        scenario = self.scenarios[0]
        docs = self.ranked_docs(scenario)
        as_of = demo.BASE_TIME + timedelta(days=scenario.eval_day)
        shared = demo.select_context(docs, scenario, "shared", as_of, demo.TOP_K)
        temporal = demo.select_context(docs, scenario, "temporal", as_of, demo.TOP_K)
        domain = demo.select_context(docs, scenario, "domain", as_of, demo.TOP_K)

        shared_precision, _, _ = demo.counts(shared, scenario.expected_ids)
        temporal_precision, _, _ = demo.counts(temporal, scenario.expected_ids)
        precision, recall, unexpected = demo.counts(domain, scenario.expected_ids)
        self.assertLess(shared_precision, precision)
        self.assertLess(temporal_precision, precision)
        self.assertEqual((precision, recall, unexpected), (1.0, 1.0, 0))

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

    def test_empty_actor_memory_and_missing_current_answer_are_explicit(self):
        scenario = self.scenarios[1]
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
        demo.render(scenarios, embedder, (EmptyStore(), EmptyStore()))
        self.assertEqual([scenario.query for scenario in scenarios], embedder.inputs)

    def test_domain_template_declares_distinct_scope_and_slots(self):
        account, repository = (scenario.pack for scenario in self.scenarios)
        self.assertEqual(account.required_scope_keys, ("tenant_id", "account_id"))
        self.assertEqual(repository.required_scope_keys, ("org_id", "repo_id"))
        self.assertIn("role:vp_infrastructure", account.topic_map()["stakeholder_map"].allowed_slots)
        self.assertIn("subsystem:rpc_auth", repository.topic_map()["architecture_decision"].allowed_slots)


if __name__ == "__main__":
    unittest.main()
