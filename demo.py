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
    ),
)

REPOSITORY_PACK = DomainContextPack(
    "software_repository_context",
    "Software Repository",
    ("org_id", "repo_id"),
    (
        TopicPolicy("architecture_decision", "CANONICAL_SLOT", ("subsystem:rpc_auth",)),
        TopicPolicy("operational_workaround", "CANONICAL_SLOT", ("workaround:worker_pool",)),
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
class Scenario:
    pack: DomainContextPack
    scope: dict[str, str]
    actor: str
    query: str
    eval_day: int
    facts: tuple[SyntheticFact, ...]
    expected_ids: frozenset[str]
    context_requirements: tuple[ContextRequirement, ...] = ()


@dataclass(frozen=True)
class ContextRequirement:
    label: str
    topic: str
    slot: str


class Embedder(Protocol):
    dimensions: int
    label: str

    def embed(self, text: str) -> list[float]: ...


def build_scenarios() -> tuple[Scenario, ...]:
    acme = {"tenant_id": "org_northstar", "account_id": "acct_acme_corp"}
    globex = {"tenant_id": "org_northstar", "account_id": "acct_globex"}
    payments = {"org_id": "core-platform", "repo_id": "payments-service"}

    account = Scenario(
        pack=ACCOUNT_PACK,
        scope=acme,
        actor="csm_priya",
        query="Who is the executive sponsor and what procurement or security blockers apply?",
        eval_day=75,
        expected_ids=frozenset({"acme_dana", "acme_soc2"}),
        facts=(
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
        ),
    )
    repository = Scenario(
        pack=REPOSITORY_PACK,
        scope=payments,
        actor="coding_agent_pr_bot",
        query="How are internal RPCs authenticated and what is the current worker concurrency?",
        eval_day=50,
        expected_ids=frozenset({"payments_adr019"}),
        context_requirements=(
            ContextRequirement(
                "current worker concurrency", "operational_workaround", "workaround:worker_pool"
            ),
        ),
        facts=(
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
        ),
    )
    return account, repository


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
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def counts(selected: list[dict[str, Any]], expected: frozenset[str]) -> tuple[float, float, int]:
    selected_ids = {doc["fact_id"] for doc in selected}
    relevant = len(selected_ids & expected)
    precision = relevant / len(selected_ids) if selected_ids else 0.0
    recall = relevant / len(expected) if expected else 1.0
    return precision, recall, len(selected_ids - expected)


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

    stores = []
    for scenario in build_scenarios():
        collection = client[db_name][f"context_{scenario.pack.pack_id}"]
        collection.insert_many([materialize(fact, embedder) for fact in scenario.facts])
        index_name = "context_vector_idx"
        collection.create_search_index(SearchIndexModel(
            definition=scenario.pack.build_vector_index_definition(embedder.dimensions),
            name=index_name,
            type="vectorSearch",
        ))
        wait_for_index(collection, index_name, timeout)
        stores.append(AtlasVectorStore(collection, index_name))
    return tuple(stores)


def render(scenarios: tuple[Scenario, ...], embedder: Embedder, stores: tuple[AtlasVectorStore, ...] | None) -> str:
    lines = [
        "DOMAIN CONTEXT LAYER — FIXED SYNTHETIC FACTS",
        f"Embedder: {embedder.label}",
        f"Retrieval: {'Atlas $vectorSearch' if stores else 'in-memory cosine ranking'}",
        "Expected fact IDs are labeled in the fixture before retrieval.",
        "",
    ]
    strategies = ("actor", "shared", "temporal", "domain")
    labels = {
        "actor": "Actor-scoped memory",
        "shared": "Flat shared vector memory",
        "temporal": "Scoped temporal graph (no TTL / admission)",
        "domain": "Domain context policy",
    }
    for index, scenario in enumerate(scenarios):
        as_of = BASE_TIME + timedelta(days=scenario.eval_day)
        query_vector = embedder.embed(scenario.query)
        ranked_docs: list[dict[str, Any]] | None = None
        if not stores:
            docs = [materialize(fact, embedder) for fact in scenario.facts]
            ranked_docs = sorted(
                docs,
                key=lambda doc: _cosine_similarity(query_vector, doc["embedding"]),
                reverse=True,
            )
        lines += [
            f"{scenario.pack.display_name} — day {scenario.eval_day}",
            f"  Query: {scenario.query}",
            f"  Expected fact IDs: {', '.join(sorted(scenario.expected_ids))}",
        ]
        for strategy in strategies:
            if stores:
                selected = stores[index].search(scenario, query_vector, strategy, TOP_K, as_of)
            else:
                assert ranked_docs is not None
                selected = select_context(ranked_docs, scenario, strategy, as_of, TOP_K)
            precision, recall, contamination = counts(selected, scenario.expected_ids)
            found = ", ".join(doc["fact_id"] for doc in selected) or "(empty)"
            lines.append(
                f"  {labels[strategy]}: P={precision:.2f} R={recall:.2f} "
                f"unexpected={contamination}; selected=[{found}]"
            )
            if strategy == "domain":
                for doc in selected:
                    lines.append(f"    - {doc['fact']}")
                for unanswered in unanswered_requirements(scenario, selected):
                    lines.append(f"    - Unanswered: {unanswered}")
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
