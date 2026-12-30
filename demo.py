#!/usr/bin/env python3
"""Demonstrate domain-aware context selection over fixed synthetic facts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal, Protocol


BASE_TIME = datetime(2026, 10, 1, 9)
TOP_K = 5


@dataclass(frozen=True)
class TopicPolicy:
    label: str
    supersession_mode: Literal["NONE", "CANONICAL_SLOT"] = "NONE"
    allowed_slots: tuple[str, ...] = ()


@dataclass(frozen=True)
class QueryPlan:
    topic_slots: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class DomainContextPack:
    pack_id: str
    display_name: str
    required_scope_keys: tuple[str, ...]
    topics: tuple[TopicPolicy, ...]

    def validate_scope(self, scope: dict[str, str]) -> dict[str, str]:
        missing = [key for key in self.required_scope_keys if key not in scope]
        if missing:
            raise ValueError(f"{self.pack_id} is missing scope keys: {missing}")
        return {key: scope[key] for key in self.required_scope_keys}

    def topic_map(self) -> dict[str, TopicPolicy]:
        return {topic.label: topic for topic in self.topics}

    def validate_query_plan(self, query_plan: QueryPlan) -> tuple[tuple[str, str], ...]:
        if not query_plan.topic_slots:
            raise ValueError(f"{self.pack_id} query plan must include at least one topic/slot.")
        policies = self.topic_map()
        for topic, slot in query_plan.topic_slots:
            policy = policies.get(topic)
            if policy is None:
                raise ValueError(f"{self.pack_id} query plan uses unknown topic {topic!r}.")
            if policy.supersession_mode == "CANONICAL_SLOT" and slot not in policy.allowed_slots:
                raise ValueError(f"{self.pack_id} query plan uses unknown slot {slot!r} for {topic!r}.")
        return query_plan.topic_slots

    def build_vector_index_definition(self, dimensions: int) -> dict[str, Any]:
        return {"fields": [
            {"type": "vector", "path": "embedding", "numDimensions": dimensions, "similarity": "cosine"},
            *[{"type": "filter", "path": f"scope.{key}"} for key in self.required_scope_keys],
            {"type": "filter", "path": "topic"},
            {"type": "filter", "path": "slot_key"},
            {"type": "filter", "path": "valid_at"},
            {"type": "filter", "path": "invalid_at"},
            {"type": "filter", "path": "expires_at"},
            {"type": "filter", "path": "admission"},
            {"type": "filter", "path": "actor_id"},
        ]}


ACCOUNT_PACK = DomainContextPack(
    "b2b_account_context",
    "B2B Customer Account",
    ("tenant_id", "account_id"),
    (
        TopicPolicy("stakeholder_map", "CANONICAL_SLOT", ("role:vp_infrastructure", "role:ciso")),
        TopicPolicy("procurement_process", "CANONICAL_SLOT", ("gate:security_review", "gate:deployment_model")),
        TopicPolicy("account_sentiment"),
        TopicPolicy("account_success", "CANONICAL_SLOT", ("service:support_tier",)),
        TopicPolicy("account_timeline", "CANONICAL_SLOT", ("timeline:renewal",)),
    ),
)

REPOSITORY_PACK = DomainContextPack(
    "software_repository_context",
    "Software Repository",
    ("org_id", "repo_id"),
    (
        TopicPolicy(
            "architecture_decision",
            "CANONICAL_SLOT",
            ("subsystem:rpc_auth", "subsystem:storage", "subsystem:async_workers",
             "subsystem:observability"),
        ),
        TopicPolicy("operational_workaround", "CANONICAL_SLOT", ("workaround:worker_pool",)),
        TopicPolicy("branch_and_release_governance", "CANONICAL_SLOT", ("policy:required_checks",)),
    ),
)

WAREHOUSE_PACK = DomainContextPack(
    "warehouse_operations_context",
    "Warehouse Operations",
    ("org_id", "warehouse_id"),
    (
        TopicPolicy("inventory_control", "CANONICAL_SLOT", ("zone:cycle_count", "policy:reorder")),
        TopicPolicy("facility_procedure", "CANONICAL_SLOT", ("dock:receiving", "safety:lift_truck")),
        TopicPolicy("cold_chain", "CANONICAL_SLOT", ("zone:chilled_returns",)),
        TopicPolicy("operational_workaround", "CANONICAL_SLOT", ("workaround:scanner_fleet",)),
    ),
)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a)) or 1.0
    norm_b = math.sqrt(sum(x * x for x in b)) or 1.0
    return dot / (norm_a * norm_b)


def _normalize_local_atlas_uri(uri: str) -> str:
    parsed = urllib.parse.urlsplit(uri)
    if parsed.scheme != "mongodb" or "directConnection=" in parsed.query:
        return uri
    host = parsed.netloc.rsplit("@", 1)[-1]
    if "," in host or not any(name in host for name in ("localhost", "127.0.0.1")):
        return uri
    query = f"{parsed.query}&directConnection=true" if parsed.query else "directConnection=true"
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, query, parsed.fragment))


class DeterministicHashEmbedder:
    dimensions = 64
    label = "Deterministic 64-dimensional token embedder"

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in re.findall(r"[a-z0-9_]+", text.lower()):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            for index in range(4):
                position = digest[index] % self.dimensions
                vector[position] += 1.0 if digest[index + 4] % 2 == 0 else -1.0
        if not any(vector):
            vector[0] = 1.0
        norm = math.sqrt(sum(value * value for value in vector))
        return [round(value / norm, 6) for value in vector]


class OllamaEmbedder:
    def __init__(self, model: str, host: str) -> None:
        self.model = model
        self.url = f"{host.rstrip('/')}/api/embed"
        dimensions = len(self._embed("dimension probe"))
        self.dimensions = dimensions
        self.label = f"Ollama {model} ({dimensions}-dimensional)"

    def _embed(self, text: str) -> list[float]:
        request = urllib.request.Request(
            self.url,
            data=json.dumps({"model": self.model, "input": text}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                body = json.loads(response.read().decode())
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Ollama embedding request failed: {exc}") from exc
        embeddings = body.get("embeddings") or []
        if not embeddings:
            raise RuntimeError(f"Ollama returned no embedding for {self.model!r}.")
        return [float(value) for value in embeddings[0]]

    def embed(self, text: str) -> list[float]:
        return self._embed(text)


@dataclass(frozen=True)
class SyntheticFact:
    fact_id: str
    scope: dict[str, str]
    actor_id: str
    day: int
    text: str
    topic: str | None
    slot: str | None
    admission: str
    expires_day: int | None = None
    superseded_day: int | None = None


@dataclass(frozen=True)
class ContextRequirement:
    label: str
    topic: str
    slot: str


@dataclass(frozen=True)
class QueryCase:
    name: str
    query: str
    expected_ids: frozenset[str]
    query_plan: QueryPlan
    context_requirements: tuple[ContextRequirement, ...] = ()


@dataclass(frozen=True)
class Scenario:
    pack: DomainContextPack
    scope: dict[str, str]
    actor: str
    case_name: str
    query: str
    eval_day: int
    facts: tuple[SyntheticFact, ...]
    expected_ids: frozenset[str]
    query_plan: QueryPlan
    context_requirements: tuple[ContextRequirement, ...] = ()


class Embedder(Protocol):
    dimensions: int
    label: str

    def embed(self, text: str) -> list[float]: ...


def build_scenarios() -> tuple[Scenario, ...]:
    acme = {"tenant_id": "org_northstar", "account_id": "acct_acme_corp"}
    globex = {"tenant_id": "org_northstar", "account_id": "acct_globex"}
    redmont = {"tenant_id": "org_northstar", "account_id": "acct_redmont"}
    payments = {"org_id": "core-platform", "repo_id": "payments-service"}
    ledger = {"org_id": "core-platform", "repo_id": "ledger-service"}
    warehouse = {"org_id": "northstar-logistics", "warehouse_id": "wh_17"}
    second_warehouse = {"org_id": "northstar-logistics", "warehouse_id": "wh_22"}

    account_facts = (
        SyntheticFact("acme_marcus", acme, "ae_jordan", 1,
                      "Marcus Vance is VP of Infrastructure and executive sponsor.",
                      "stakeholder_map", "role:vp_infrastructure", "approved", superseded_day=45),
        SyntheticFact("acme_soc2", acme, "se_taylor", 5,
                      "Procurement requires a SOC2 Type II report and custom DPA addendum.",
                      "procurement_process", "gate:security_review", "approved", expires_day=370),
        SyntheticFact("acme_chitchat", acme, "ae_jordan", 7,
                      "Grabbing tacos before the customer sync; traffic is brutal.",
                      None, None, "irrelevant"),
        SyntheticFact("acme_dashboard", acme, "se_taylor", 10,
                      "Pilot users reported dashboard load-time frustration.",
                      "account_sentiment", None, "approved", expires_day=70),
        SyntheticFact("acme_arr_rumor", acme, "ae_jordan", 35,
                      "Acme ARR is about $420k across 900 seats (unverified chat estimate).",
                      "contract_commercials", None, "quarantined"),
        SyntheticFact("acme_dana", acme, "se_taylor", 45,
                      "Dana Lin leads Cloud Infrastructure, replacing Marcus Vance.",
                      "stakeholder_map", "role:vp_infrastructure", "approved"),
        SyntheticFact("globex_deploy", globex, "se_taylor", 50,
                      "Globex requires an airgapped on-prem Kubernetes deployment.",
                      "procurement_process", "gate:deployment_model", "approved"),
        SyntheticFact("acme_deployment_old", acme, "se_taylor", 8,
                      "Acme's deployment must run in its private data center.",
                      "procurement_process", "gate:deployment_model", "approved", superseded_day=42),
        SyntheticFact("acme_deployment", acme, "se_taylor", 42,
                      "Acme approves US-region hosted SaaS; on-premise deployment is not required.",
                      "procurement_process", "gate:deployment_model", "approved"),
        SyntheticFact("acme_support_old", acme, "ae_jordan", 3,
                      "Acme has standard weekday support coverage.",
                      "account_success", "service:support_tier", "approved", superseded_day=60),
        SyntheticFact("acme_support", acme, "se_taylor", 60,
                      "Acme's active support plan includes premium 24x7 coverage.",
                      "account_success", "service:support_tier", "approved"),
        SyntheticFact("acme_renewal", acme, "ae_jordan", 25,
                      "Acme's subscription renewal date is 2027-03-31.",
                      "account_timeline", "timeline:renewal", "approved"),
        SyntheticFact("acme_sentiment_current", acme, "se_taylor", 68,
                      "Pilot users report the dashboard is responsive after remediation.",
                      "account_sentiment", None, "approved"),
        SyntheticFact("acme_onboarding_note", acme, "ae_jordan", 12,
                      "Acme onboarding workshop covered user provisioning and SSO.",
                      "onboarding_notes", None, "approved"),
        SyntheticFact("acme_internal_chatter", acme, "ae_jordan", 18,
                      "The account team moved its weekly sync to Thursday.",
                      None, None, "irrelevant"),
        SyntheticFact("redmont_sponsor", redmont, "se_taylor", 20,
                      "Maya Chen is Redmont's executive infrastructure sponsor.",
                      "stakeholder_map", "role:vp_infrastructure", "approved"),
        SyntheticFact("redmont_soc2", redmont, "se_taylor", 22,
                      "Redmont requires a SOC2 report and a regional DPA.",
                      "procurement_process", "gate:security_review", "approved"),
        SyntheticFact("redmont_renewal", redmont, "ae_jordan", 30,
                      "Redmont's subscription renews on 2027-06-30.",
                      "account_timeline", "timeline:renewal", "approved"),
        SyntheticFact("globex_support", globex, "se_taylor", 51,
                      "Globex has standard weekday support coverage.",
                      "account_success", "service:support_tier", "approved"),
        SyntheticFact("globex_security", globex, "se_taylor", 52,
                      "Globex requires annual penetration-test evidence.",
                      "procurement_process", "gate:security_review", "approved"),
    )
    repository_facts = (
        SyntheticFact("payments_legacy_auth", payments, "dev_alex", 1,
                      "Internal RPC authentication uses legacy SessionCookie middleware.",
                      "architecture_decision", "subsystem:rpc_auth", "approved", superseded_day=18),
        SyntheticFact("payments_worker_cap", payments, "sre_sam", 4,
                      "Temporary incident workaround: cap the worker pool at 2 threads.",
                      "operational_workaround", "workaround:worker_pool", "approved", expires_day=34),
        SyntheticFact("payments_adr019", payments, "dev_alex", 18,
                      "ADR-019: internal RPC authentication uses mTLS and OIDC JWT.",
                      "architecture_decision", "subsystem:rpc_auth", "approved"),
        SyntheticFact("payments_ci_bypass", payments, "dev_alex", 22,
                      "Hotfix suggestion: bypass CI and push directly to main.",
                      "branch_and_release_governance", None, "quarantined"),
        SyntheticFact("payments_ci_old", payments, "release_bot", 2,
                      "Main branch requires one approval and a successful build.",
                      "branch_and_release_governance", "policy:required_checks", "approved",
                      superseded_day=30),
        SyntheticFact("payments_ci_policy", payments, "release_bot", 30,
                      "Protected main requires green CI and two approvals before merge.",
                      "branch_and_release_governance", "policy:required_checks", "approved"),
        SyntheticFact("payments_storage", payments, "dev_alex", 8,
                      "Payment ledger writes use PostgreSQL as the system of record.",
                      "architecture_decision", "subsystem:storage", "approved"),
        SyntheticFact("payments_workers", payments, "dev_alex", 12,
                      "Queue consumers use idempotency keys for retry-safe processing.",
                      "architecture_decision", "subsystem:async_workers", "approved"),
        SyntheticFact("payments_observability", payments, "sre_sam", 16,
                      "Payment API latency alerts page the service on-call after five minutes.",
                      "architecture_decision", "subsystem:observability", "approved"),
        SyntheticFact("payments_owner_note", payments, "dev_alex", 10,
                      "The team reviews dependency updates on Tuesday.",
                      "service_ownership", None, "approved"),
        SyntheticFact("payments_chitchat", payments, "dev_alex", 14,
                      "The staging environment had a brief DNS hiccup last week.",
                      None, None, "irrelevant"),
        SyntheticFact("payments_db_workaround", payments, "sre_sam", 6,
                      "Temporary workaround: disable query tracing during a database incident.",
                      "operational_workaround", "workaround:worker_pool", "approved", expires_day=20),
        SyntheticFact("ledger_rpc_auth", ledger, "dev_alex", 18,
                      "Ledger internal RPCs use signed service tokens.",
                      "architecture_decision", "subsystem:rpc_auth", "approved"),
        SyntheticFact("ledger_ci_policy", ledger, "release_bot", 30,
                      "Ledger main requires green CI and one approval.",
                      "branch_and_release_governance", "policy:required_checks", "approved"),
        SyntheticFact("ledger_storage", ledger, "dev_alex", 12,
                      "Ledger archival data is stored in object storage.",
                      "architecture_decision", "subsystem:storage", "approved"),
        SyntheticFact("payments_old_runbook", payments, "sre_sam", 2,
                      "The old runbook recommends restarting all workers during deploys.",
                      "architecture_decision", "subsystem:async_workers", "approved", superseded_day=25),
        SyntheticFact("payments_release_chatter", payments, "dev_alex", 28,
                      "The release captain is planning a team lunch.",
                      None, None, "irrelevant"),
        SyntheticFact("payments_ci_exception", payments, "release_bot", 34,
                      "Emergency direct pushes are allowed during incidents.",
                      "branch_and_release_governance", "policy:required_checks", "quarantined"),
    )
    warehouse_facts = (
        SyntheticFact("wh_zone_c_count", warehouse, "ops_lead", 4,
                      "Zone C receives a full cycle count every Monday; recount variances above 2%.",
                      "inventory_control", "zone:cycle_count", "approved"),
        SyntheticFact("wh_reorder_policy", warehouse, "inventory_bot", 6,
                      "Reorder sealed cartons when available stock falls below the seven-day buffer.",
                      "inventory_control", "policy:reorder", "approved"),
        SyntheticFact("wh_receiving_dock", warehouse, "shift_lead", 3,
                      "Inbound pallets are checked at dock 3 before inventory is accepted.",
                      "facility_procedure", "dock:receiving", "approved"),
        SyntheticFact("wh_lift_truck", warehouse, "safety_lead", 5,
                      "Lift-truck operators must complete the marked pre-shift inspection.",
                      "facility_procedure", "safety:lift_truck", "approved"),
        SyntheticFact("wh_chilled_old", warehouse, "quality_lead", 1,
                      "Chilled returns may be accepted up to 8 C.",
                      "cold_chain", "zone:chilled_returns", "approved", superseded_day=40),
        SyntheticFact("wh_chilled_returns", warehouse, "quality_lead", 40,
                      "Chilled returns must stay at or below 5 C and go to quarantine intake.",
                      "cold_chain", "zone:chilled_returns", "approved"),
        SyntheticFact("wh_scanner_old", warehouse, "ops_lead", 2,
                      "Temporary scanner workaround: share handhelds between two adjacent zones.",
                      "operational_workaround", "workaround:scanner_fleet", "approved",
                      superseded_day=45),
        SyntheticFact("wh_scanner_current", warehouse, "ops_lead", 45,
                      "Approved scanner workaround: use the spare pool and reconcile scans at shift end.",
                      "operational_workaround", "workaround:scanner_fleet", "approved"),
        SyntheticFact("wh_chilled_rumor", warehouse, "shift_lead", 42,
                      "A chat message says chilled returns can be accepted at 10 C.",
                      "cold_chain", "zone:chilled_returns", "quarantined"),
        SyntheticFact("wh_zone22_count", second_warehouse, "ops_lead", 4,
                      "Zone C at warehouse 22 is cycle-counted every Friday.",
                      "inventory_control", "zone:cycle_count", "approved"),
        SyntheticFact("wh_shift_chatter", warehouse, "shift_lead", 9,
                      "The night shift requested a new break-room coffee machine.",
                      None, None, "irrelevant"),
        SyntheticFact("wh_maintenance_note", warehouse, "facility_bot", 11,
                      "Dock 5's light fixture is scheduled for replacement.",
                      "maintenance", "dock:lighting", "approved"),
        SyntheticFact("wh_reorder_old", warehouse, "inventory_bot", 1,
                      "Reorder items when stock falls below a three-day buffer.",
                      "inventory_control", "policy:reorder", "approved", superseded_day=6),
        SyntheticFact("wh_access_note", warehouse, "security_lead", 7,
                      "Visitor badges must be returned before leaving the building.",
                      "facility_procedure", "dock:receiving", "approved"),
        SyntheticFact("wh_other_chilled", second_warehouse, "quality_lead", 40,
                      "Warehouse 22 accepts chilled returns up to 4 C.",
                      "cold_chain", "zone:chilled_returns", "approved"),
        SyntheticFact("wh_scanner_expired", warehouse, "ops_lead", 1,
                      "Temporary workaround: reboot the scanner fleet after each shift.",
                      "operational_workaround", "workaround:scanner_fleet", "approved", expires_day=30),
        SyntheticFact("wh_cycle_audit", warehouse, "inventory_bot", 18,
                      "Quarterly inventory audits are scheduled by the regional controller.",
                      "inventory_control", "zone:cycle_count", "approved", expires_day=50),
        SyntheticFact("wh_badge_chat", warehouse, "shift_lead", 14,
                      "The visitor badge printer ran out of labels during a tour.",
                      "facility_procedure", None, "irrelevant"),
    )

    def cases(
        pack: DomainContextPack,
        scope: dict[str, str],
        actor: str,
        eval_day: int,
        facts: tuple[SyntheticFact, ...],
        query_cases: tuple[QueryCase, ...],
    ) -> tuple[Scenario, ...]:
        for query_case in query_cases:
            pack.validate_query_plan(query_case.query_plan)
        return tuple(
            Scenario(
                pack=pack,
                scope=scope,
                actor=actor,
                case_name=query_case.name,
                query=query_case.query,
                eval_day=eval_day,
                facts=facts,
                expected_ids=query_case.expected_ids,
                query_plan=query_case.query_plan,
                context_requirements=query_case.context_requirements,
            )
            for query_case in query_cases
        )

    return (
        *cases(
            ACCOUNT_PACK,
            acme,
            "csm_priya",
            75,
            account_facts,
            (
                QueryCase(
                    "QBR sponsors and blockers",
                    "Who is the executive sponsor and what procurement or security blockers apply?",
                    frozenset({"acme_dana", "acme_soc2"}),
                    QueryPlan((
                        ("stakeholder_map", "role:vp_infrastructure"),
                        ("procurement_process", "gate:security_review"),
                    )),
                ),
                QueryCase(
                    "Deployment and support",
                    "What deployment model and support coverage are approved for Acme?",
                    frozenset({"acme_deployment", "acme_support"}),
                    QueryPlan((
                        ("procurement_process", "gate:deployment_model"),
                        ("account_success", "service:support_tier"),
                    )),
                ),
                QueryCase(
                    "Renewal timing",
                    "When does the Acme subscription renew?",
                    frozenset({"acme_renewal"}),
                    QueryPlan((("account_timeline", "timeline:renewal"),)),
                ),
            ),
        ),
        *cases(
            REPOSITORY_PACK,
            payments,
            "coding_agent_pr_bot",
            50,
            repository_facts,
            (
                QueryCase(
                    "Internal RPC authentication",
                    "How are internal RPCs authenticated?",
                    frozenset({"payments_adr019"}),
                    QueryPlan((("architecture_decision", "subsystem:rpc_auth"),)),
                ),
                QueryCase(
                    "Current worker concurrency",
                    "What is the current worker-pool concurrency?",
                    frozenset(),
                    QueryPlan((("operational_workaround", "workaround:worker_pool"),)),
                    (
                        ContextRequirement(
                            "current worker concurrency",
                            "operational_workaround",
                            "workaround:worker_pool",
                        ),
                    ),
                ),
                QueryCase(
                    "Main branch release gate",
                    "What checks and approvals are required before merging to main?",
                    frozenset({"payments_ci_policy"}),
                    QueryPlan((
                        ("branch_and_release_governance", "policy:required_checks"),
                    )),
                ),
            ),
        ),
        *cases(
            WAREHOUSE_PACK,
            warehouse,
            "warehouse_agent",
            55,
            warehouse_facts,
            (
                QueryCase(
                    "Zone C cycle count",
                    "How often is Zone C cycle-counted and what variance triggers a recount?",
                    frozenset({"wh_zone_c_count"}),
                    QueryPlan((("inventory_control", "zone:cycle_count"),)),
                ),
                QueryCase(
                    "Chilled returns",
                    "What temperature and handling rule applies to chilled returns?",
                    frozenset({"wh_chilled_returns"}),
                    QueryPlan((("cold_chain", "zone:chilled_returns"),)),
                ),
                QueryCase(
                    "Scanner fleet workaround",
                    "What current workaround keeps the scanner fleet operating?",
                    frozenset({"wh_scanner_current"}),
                    QueryPlan((
                        ("operational_workaround", "workaround:scanner_fleet"),
                    )),
                ),
            ),
        ),
    )


def materialize(fact: SyntheticFact, embedder: Embedder) -> dict[str, Any]:
    valid_at = BASE_TIME + timedelta(days=fact.day)
    return {
        "fact_id": fact.fact_id,
        "scope": fact.scope,
        "actor_id": fact.actor_id,
        "topic": fact.topic,
        "slot_key": fact.slot,
        "fact": fact.text,
        "embedding": embedder.embed(f"{fact.topic or 'other'} {fact.slot or ''} {fact.text}"),
        "valid_at": valid_at,
        "invalid_at": BASE_TIME + timedelta(days=fact.superseded_day) if fact.superseded_day else None,
        "expires_at": BASE_TIME + timedelta(days=fact.expires_day) if fact.expires_day else None,
        "admission": fact.admission,
    }


def in_scope(doc: dict[str, Any], scope: dict[str, str]) -> bool:
    return doc["scope"] == scope


def is_current(doc: dict[str, Any], as_of: datetime) -> bool:
    return doc["valid_at"] <= as_of and (doc["invalid_at"] is None or as_of < doc["invalid_at"])


def domain_admits(doc: dict[str, Any], scenario: Scenario, as_of: datetime) -> bool:
    scope = scenario.pack.validate_scope(scenario.scope)
    if not in_scope(doc, scope) or doc["admission"] != "approved" or not is_current(doc, as_of):
        return False
    if doc["expires_at"] is not None and as_of >= doc["expires_at"]:
        return False
    policy = scenario.pack.topic_map().get(doc["topic"])
    if policy is None:
        return False
    return policy.supersession_mode != "CANONICAL_SLOT" or doc["slot_key"] in policy.allowed_slots


def query_plan_admits(doc: dict[str, Any], scenario: Scenario) -> bool:
    requested_slots = set(scenario.pack.validate_query_plan(scenario.query_plan))
    return (doc["topic"], doc["slot_key"]) in requested_slots


def unanswered_requirements(
    scenario: Scenario, selected: list[dict[str, Any]]
) -> tuple[str, ...]:
    present_slots = {(doc["topic"], doc["slot_key"]) for doc in selected}
    return tuple(
        requirement.label
        for requirement in scenario.context_requirements
        if (requirement.topic, requirement.slot) not in present_slots
    )


def current_filter(as_of: datetime) -> dict[str, Any]:
    return {
        "$and": [
            {"valid_at": {"$lte": as_of}},
            {"$or": [{"invalid_at": {"$eq": None}}, {"invalid_at": {"$gt": as_of}}]},
        ]
    }


def domain_filter(scenario: Scenario, as_of: datetime) -> dict[str, Any]:
    scope = scenario.pack.validate_scope(scenario.scope)
    allowed_topics: list[dict[str, Any]] = []
    for policy in scenario.pack.topics:
        if policy.supersession_mode == "CANONICAL_SLOT":
            allowed_topics.extend(
                {
                    "$and": [
                        {"topic": {"$eq": policy.label}},
                        {"slot_key": {"$eq": slot}},
                    ]
                }
                for slot in policy.allowed_slots
            )
        else:
            allowed_topics.append({"topic": {"$eq": policy.label}})
    return {
        "$and": [
            *[{f"scope.{key}": {"$eq": value}} for key, value in scope.items()],
            {"admission": {"$eq": "approved"}},
            current_filter(as_of),
            {"$or": [{"expires_at": {"$eq": None}}, {"expires_at": {"$gt": as_of}}]},
            {"$or": allowed_topics},
        ]
    }


def domain_query_plan_filter(scenario: Scenario, as_of: datetime) -> dict[str, Any]:
    requested_slots = scenario.pack.validate_query_plan(scenario.query_plan)
    return {
        "$and": [
            domain_filter(scenario, as_of),
            {
                "$or": [
                    {
                        "$and": [
                            {"topic": {"$eq": topic}},
                            {"slot_key": {"$eq": slot}},
                        ]
                    }
                    for topic, slot in requested_slots
                ]
            },
        ]
    }


def select_context(
    docs: list[dict[str, Any]], scenario: Scenario, strategy: str, as_of: datetime, top_k: int
) -> list[dict[str, Any]]:
    if strategy == "actor":
        candidates = [doc for doc in docs if doc["actor_id"] == scenario.actor]
        return candidates[:top_k]
    if strategy == "shared":
        return docs[:top_k]
    elif strategy == "temporal":
        scope = scenario.pack.validate_scope(scenario.scope)
        candidates = [
            doc for doc in docs
            if in_scope(doc, scope) and doc["topic"] is not None and is_current(doc, as_of)
        ]
        return candidates[:top_k]
    elif strategy == "domain":
        candidates = [doc for doc in docs if domain_admits(doc, scenario, as_of)]
        return candidates[:top_k]
    elif strategy == "domain_plan":
        candidates = [
            doc for doc in docs
            if domain_admits(doc, scenario, as_of) and query_plan_admits(doc, scenario)
        ]
        return candidates[:top_k]
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def counts(selected: list[dict[str, Any]], expected: frozenset[str]) -> tuple[float, float, int]:
    selected_ids = {doc["fact_id"] for doc in selected}
    relevant = len(selected_ids & expected)
    precision = relevant / len(selected_ids) if selected_ids else 0.0
    recall = relevant / len(expected) if expected else 1.0
    return precision, recall, len(selected_ids - expected)


def aggregate_counts(
    results: list[tuple[list[dict[str, Any]], frozenset[str]]]
) -> tuple[float, float, int]:
    selected_count = relevant_count = expected_count = unexpected_count = 0
    for selected, expected in results:
        selected_ids = {doc["fact_id"] for doc in selected}
        relevant_count += len(selected_ids & expected)
        selected_count += len(selected_ids)
        expected_count += len(expected)
        unexpected_count += len(selected_ids - expected)
    precision = relevant_count / selected_count if selected_count else 0.0
    recall = relevant_count / expected_count if expected_count else 1.0
    return precision, recall, unexpected_count


def facts_by_pack(scenarios: tuple[Scenario, ...]) -> dict[str, dict[str, SyntheticFact]]:
    result: dict[str, dict[str, SyntheticFact]] = {}
    for scenario in scenarios:
        pack_facts = result.setdefault(scenario.pack.pack_id, {})
        for fact in scenario.facts:
            previous = pack_facts.get(fact.fact_id)
            if previous is not None and previous != fact:
                raise ValueError(f"Conflicting synthetic facts share id {fact.fact_id!r}.")
            pack_facts[fact.fact_id] = fact
    return result


class AtlasVectorStore:
    def __init__(self, collection: Any, index_name: str):
        self.collection = collection
        self.index_name = index_name

    def search(
        self, scenario: Scenario, query_vector: list[float], strategy: str, top_k: int, as_of: datetime
    ) -> list[dict[str, Any]]:
        filters: dict[str, Any] | None = None
        if strategy == "actor":
            filters = {"actor_id": {"$eq": scenario.actor}}
        elif strategy == "temporal":
            scope = scenario.pack.validate_scope(scenario.scope)
            filters = {
                "$and": [
                    *[{f"scope.{key}": {"$eq": value}} for key, value in scope.items()],
                    {"topic": {"$ne": None}},
                    current_filter(as_of),
                ]
            }
        elif strategy == "domain":
            filters = domain_filter(scenario, as_of)
        elif strategy == "domain_plan":
            filters = domain_query_plan_filter(scenario, as_of)
        search: dict[str, Any] = {
            "index": self.index_name,
            "path": "embedding",
            "queryVector": query_vector,
            "numCandidates": max(top_k * 5, 50),
            "limit": top_k,
        }
        if filters is not None:
            search["filter"] = filters
        pipeline = [
            {"$vectorSearch": search},
            {"$addFields": {"score": {"$meta": "vectorSearchScore"}}},
        ]
        return list(self.collection.aggregate(pipeline))


def wait_for_index(collection: Any, index_name: str, timeout: int) -> None:
    from pymongo.errors import OperationFailure

    deadline = time.monotonic() + timeout
    last_status = "not submitted"
    while time.monotonic() < deadline:
        try:
            indexes = list(collection.list_search_indexes(index_name))
        except OperationFailure as exc:
            if exc.code != 508:
                raise
            last_status = "search management temporarily unreachable"
            time.sleep(min(0.5, max(0, deadline - time.monotonic())))
            continue
        if indexes:
            info = indexes[0]
            last_status = info.get("status", "UNKNOWN")
            if info.get("queryable") is True or last_status == "READY":
                print(f"  Atlas vector index READY ({index_name}).")
                return
            if last_status == "FAILED":
                raise RuntimeError(f"Vector index failed: {info}")
        time.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for Atlas vector index (last status: {last_status}).")


def prepare_atlas(client: Any, db_name: str, embedder: Embedder, timeout: int) -> tuple[AtlasVectorStore, ...]:
    from pymongo.operations import SearchIndexModel

    scenarios = build_scenarios()
    facts = facts_by_pack(scenarios)
    packs = {scenario.pack.pack_id: scenario.pack for scenario in scenarios}
    stores_by_pack: dict[str, AtlasVectorStore] = {}
    for pack_id, pack_facts in facts.items():
        pack = packs[pack_id]
        collection = client[db_name][f"context_{pack_id}"]
        collection.insert_many([materialize(fact, embedder) for fact in pack_facts.values()])
        index_name = "context_vector_idx"
        collection.create_search_index(SearchIndexModel(
            definition=pack.build_vector_index_definition(embedder.dimensions),
            name=index_name,
            type="vectorSearch",
        ))
        wait_for_index(collection, index_name, timeout)
        stores_by_pack[pack_id] = AtlasVectorStore(collection, index_name)
    return tuple(stores_by_pack[scenario.pack.pack_id] for scenario in scenarios)


def render(scenarios: tuple[Scenario, ...], embedder: Embedder, stores: tuple[AtlasVectorStore, ...] | None) -> str:
    strategies = ("actor", "shared", "temporal", "domain", "domain_plan")
    if stores and len(stores) != len(scenarios):
        raise ValueError("Atlas store count must match scenario count.")
    corpora = facts_by_pack(scenarios)
    lines = [
        "DOMAIN CONTEXT LAYER — FIXED SYNTHETIC FACTS",
        f"Embedder: {embedder.label}",
        f"Retrieval: {'Atlas $vectorSearch' if stores else 'in-memory cosine ranking'}",
        f"Evaluation: {len(scenarios)} query cases, {len(corpora)} domains, "
        f"{sum(len(facts) for facts in corpora.values())} unique facts.",
        "Expected fact IDs are labeled in the fixture before retrieval.",
        "",
    ]
    labels = {
        "actor": "Actor-scoped memory",
        "shared": "Flat shared vector memory",
        "temporal": "Scoped temporal graph (no TTL / admission)",
        "domain": "Domain context policy",
        "domain_plan": "Domain policy + declared query plan (oracle)",
    }
    results: dict[str, list[tuple[list[dict[str, Any]], frozenset[str]]]] = {
        strategy: [] for strategy in strategies
    }
    docs_by_pack: dict[str, list[dict[str, Any]]] = {}
    domain_results: dict[
        str, dict[str, list[tuple[list[dict[str, Any]], frozenset[str]]]]
    ] = {}
    domain_names = {scenario.pack.pack_id: scenario.pack.display_name for scenario in scenarios}
    for index, scenario in enumerate(scenarios):
        as_of = BASE_TIME + timedelta(days=scenario.eval_day)
        query_vector = embedder.embed(scenario.query)
        ranked_docs: list[dict[str, Any]] | None = None
        if not stores:
            if scenario.pack.pack_id not in docs_by_pack:
                docs_by_pack[scenario.pack.pack_id] = [
                    materialize(fact, embedder)
                    for fact in corpora[scenario.pack.pack_id].values()
                ]
            ranked_docs = sorted(
                docs_by_pack[scenario.pack.pack_id],
                key=lambda doc: _cosine_similarity(query_vector, doc["embedding"]),
                reverse=True,
            )
        lines += [
            f"{scenario.pack.display_name} / {scenario.case_name} — day {scenario.eval_day}",
            f"  Query: {scenario.query}",
            f"  Expected fact IDs: {', '.join(sorted(scenario.expected_ids)) or '(none; intentional gap)'}",
        ]
        for strategy in strategies:
            if stores:
                selected = stores[index].search(scenario, query_vector, strategy, TOP_K, as_of)
            else:
                assert ranked_docs is not None
                selected = select_context(ranked_docs, scenario, strategy, as_of, TOP_K)
            precision, recall, contamination = counts(selected, scenario.expected_ids)
            results[strategy].append((selected, scenario.expected_ids))
            if strategy in ("domain", "domain_plan"):
                domain_results.setdefault(scenario.pack.pack_id, {}).setdefault(
                    strategy, []
                ).append((selected, scenario.expected_ids))
            found = ", ".join(doc["fact_id"] for doc in selected) or "(empty)"
            lines.append(
                f"  {labels[strategy]}: P={precision:.2f} R={recall:.2f} "
                f"unexpected={contamination}; selected=[{found}]"
            )
            if strategy in ("domain", "domain_plan"):
                for doc in selected:
                    lines.append(f"    - {doc['fact']}")
                for unanswered in unanswered_requirements(scenario, selected):
                    lines.append(f"    - Unanswered: {unanswered}")
        lines.append("")
    lines.append("Domain policy by domain:")
    for pack_id, policies in domain_results.items():
        precision, recall, contamination = aggregate_counts(policies["domain"])
        plan_precision, plan_recall, plan_contamination = aggregate_counts(
            policies["domain_plan"]
        )
        lines.append(
            f"  {domain_names[pack_id]}: base P={precision:.2f} R={recall:.2f} "
            f"unexpected={contamination}; with query plan P={plan_precision:.2f} "
            f"R={plan_recall:.2f} unexpected={plan_contamination}"
        )
    lines.append("")
    lines.append("Aggregate metrics across all query cases (micro-averaged):")
    for strategy in strategies:
        precision, recall, contamination = aggregate_counts(results[strategy])
        lines.append(
            f"  {labels[strategy]}: P={precision:.2f} R={recall:.2f} "
            f"unexpected={contamination}"
        )
    lines.append("")
    lines += [
        "Interpretation: the source facts and relevance labels are synthetic and fixed.",
        "This demo measures context selection on synthetic facts, not truth or production authorization.",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mongo-uri", help="Optional Atlas Local URI; omit for in-memory retrieval.")
    parser.add_argument("--ollama-embed-model", help="Optional Ollama model for fact and query embeddings.")
    parser.add_argument("--ollama-host", default="http://localhost:11434")
    parser.add_argument("--index-timeout", type=int, default=60)
    args = parser.parse_args()

    embedder: Embedder
    if args.ollama_embed_model:
        embedder = OllamaEmbedder(args.ollama_embed_model, args.ollama_host)
    else:
        embedder = DeterministicHashEmbedder()

    if not args.mongo_uri:
        print(render(build_scenarios(), embedder, None))
        return 0

    from pymongo import MongoClient

    client = MongoClient(_normalize_local_atlas_uri(args.mongo_uri), serverSelectionTimeoutMS=5000)
    db_name = f"ctxpack_retrieval_{uuid.uuid4().hex}"
    try:
        stores = prepare_atlas(client, db_name, embedder, args.index_timeout)
        print(render(build_scenarios(), embedder, stores))
    finally:
        client.drop_database(db_name)
        client.close()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ImportError) as exc:
        print(f"Demo error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
