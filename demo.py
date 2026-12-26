#!/usr/bin/env python3
"""
demo.py — Declarative Domain Context Layers on MongoDB (Auto-Indexed + $vectorSearch)

Demonstrates how to move beyond 1:1 `user_id` assistant memory to shared, self-cleaning
Domain Context Layers (B2B Accounts, Code Repositories, Clinical Cases, Incidents)
using a single MongoDB collection:
  1. Compound B-Tree Indexes   -> O(1) hierarchical scope + atomic bi-temporal supersession
  2. Native Per-Doc TTL Index  -> `expireAfterSeconds: 0` on `expires_at` (per-topic decay)
  3. Atlas `$vectorSearch`     -> Auto-created & polled until READY, pre-filtered by
                                  lifecycle state (`is_active`, `is_quarantined`, `scope`)
  4. Authority Quarantine      -> Blocks chat rumors from overriding CRM / Git / ERP truth

Zero-friction execution modes:
  - Instant Zero-Dep (stdlib only):
      python3 demo.py
  - Live MongoDB Atlas Local Docker (auto-creates indexes & waits for mongot READY):
      docker run -d --name atlas-local -p 27017:27017 mongodb/mongodb-atlas-local
      pip install pymongo
      python3 demo.py --mongo-uri mongodb://localhost:27017
  - Full Local Stack (MongoDB Atlas Local + Ollama LLM extraction + Ollama embeddings):
      ollama pull llama3.2 && ollama pull nomic-embed-text
      python3 demo.py --mongo-uri mongodb://localhost:27017 --ollama
"""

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
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Protocol


SupersessionMode = Literal["NONE", "SINGLETON", "CANONICAL_SLOT"]


# ============================================================================
# 1. DECLARATIVE DOMAIN CONTEXT PRIMITIVE
# ============================================================================

@dataclass(frozen=True)
class TopicPolicy:
    """Domain-tuned extraction topic paired with an explicit lifecycle policy."""
    label: str
    description: str
    supersession_mode: SupersessionMode = "NONE"
    allowed_slots: tuple[str, ...] = ()
    ttl_days: int | None = None
    example_hint: str = ""

    def __post_init__(self) -> None:
        if self.supersession_mode == "CANONICAL_SLOT" and not self.allowed_slots:
            raise ValueError(
                f"Topic '{self.label}' uses CANONICAL_SLOT mode but defines no allowed_slots."
            )


@dataclass(frozen=True)
class AuthorityBoundary:
    """Protects canonical Systems of Record from conversational drift."""
    protected_domain: str
    system_of_record: str
    protected_attributes: tuple[str, ...]
    policy: Literal["QUARANTINE_WRITE", "READ_THROUGH_ONLY"] = "QUARANTINE_WRITE"


@dataclass(frozen=True)
class DomainContextPack:
    """
    Portable configuration bundle that compiles domain scope hierarchies,
    canonical slot taxonomies, per-topic TTLs, and System-of-Record guardrails
    into MongoDB indexes + LLM structured-output schemas.
    """
    pack_id: str
    display_name: str
    required_scope_keys: tuple[str, ...]
    topics: tuple[TopicPolicy, ...]
    authority_boundaries: tuple[AuthorityBoundary, ...]

    def topic_map(self) -> dict[str, TopicPolicy]:
        return {t.label: t for t in self.topics}

    def validate_scope(self, scope: dict[str, str]) -> dict[str, str]:
        missing = [k for k in self.required_scope_keys if k not in scope]
        if missing:
            raise ValueError(f"[{self.pack_id}] Missing required scope keys: {missing}")
        return {k: scope[k] for k in self.required_scope_keys}

    def build_vector_index_definition(self, num_dimensions: int) -> dict[str, Any]:
        """Builds the exact MongoDB Atlas `vectorSearch` index definition for this pack."""
        return {
            "fields": [
                {
                    "type": "vector",
                    "path": "embedding",
                    "numDimensions": num_dimensions,
                    "similarity": "cosine",
                },
                *[
                    {"type": "filter", "path": f"scope.{k}"}
                    for k in self.required_scope_keys
                ],
                {"type": "filter", "path": "topic"},
                {"type": "filter", "path": "is_active"},
                {"type": "filter", "path": "is_quarantined"},
            ]
        }

    def to_structured_output_contract(self) -> dict[str, Any]:
        """Generates strict JSON Schema contract for Ollama / OpenAI / Anthropic / Gemini."""
        all_slots = sorted({s for t in self.topics for s in t.allowed_slots})
        all_boundaries = [b.protected_domain for b in self.authority_boundaries]

        topics_guide = "\n".join(
            f"- {t.label}: {t.description} "
            f"(mode={t.supersession_mode}, allowed_slots={list(t.allowed_slots)}) "
            f"Example: {t.example_hint}"
            for t in self.topics
        )
        boundaries_guide = "\n".join(
            f"- {b.protected_domain} (SoR: {b.system_of_record}): "
            f"protected attributes = {list(b.protected_attributes)}"
            for b in self.authority_boundaries
        )

        system_prompt = (
            f"You extract durable domain context for '{self.display_name}'.\n"
            "RULES:\n"
            "1. Casual chitchat (food, traffic, weather) -> `is_relevant: false`.\n"
            "2. Durable domain signal -> `is_relevant: true`, concise self-contained "
            "`candidate_fact`, and matching `topic`.\n"
            "3. If the topic lists `allowed_slots`, map synonymous job titles or "
            "subsystems to the single matching `canonical_slot` (else null).\n"
            "4. If the utterance estimates or asserts figures/policies owned by an "
            "Authority Boundary below, set `violated_authority_domain` to that domain "
            "name (else null).\n\n"
            f"TOPICS:\n{topics_guide}\n\n"
            f"AUTHORITY BOUNDARIES:\n{boundaries_guide}"
        )

        json_schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "is_relevant": {"type": "boolean"},
                "candidate_fact": {"type": "string"},
                "topic": {
                    "type": ["string", "null"],
                    "enum": [*[t.label for t in self.topics], None],
                },
                "canonical_slot": {
                    "type": ["string", "null"],
                    "enum": [*all_slots, None],
                },
                "violated_authority_domain": {
                    "type": ["string", "null"],
                    "enum": [*all_boundaries, None],
                },
            },
            "required": [
                "is_relevant",
                "candidate_fact",
                "topic",
                "canonical_slot",
                "violated_authority_domain",
            ],
        }
        return {"system_prompt": system_prompt, "json_schema": json_schema}


# ============================================================================
# 2. TWO VERTICAL PACKS FROM ONE PRIMITIVE
# ============================================================================

B2B_ACCOUNT_PACK = DomainContextPack(
    pack_id="b2b_account_context_v1",
    display_name="B2B Customer Account Context (Sales / Solutions / CS)",
    required_scope_keys=("tenant_id", "account_id"),
    topics=(
        TopicPolicy(
            label="stakeholder_map",
            description="Decision makers, technical champions, and executive sponsors.",
            supersession_mode="CANONICAL_SLOT",
            allowed_slots=("role:vp_infrastructure", "role:ciso", "role:economic_buyer"),
            ttl_days=None,
            example_hint="'Dana Lin took over as Head of Cloud Infrastructure from Marcus.'",
        ),
        TopicPolicy(
            label="account_sentiment",
            description="Soft buying signals, pilot friction, or urgency expressed on calls.",
            supersession_mode="SINGLETON",
            ttl_days=60,  # Decays after 60 days if not reinforced
            example_hint="'Pilot users reported dashboard load-time friction this week.'",
        ),
        TopicPolicy(
            label="procurement_process",
            description="Security review gates, compliance hurdles, and legal requirements.",
            supersession_mode="CANONICAL_SLOT",
            allowed_slots=("gate:security_review", "gate:deployment_model", "gate:legal_terms"),
            ttl_days=365,
            example_hint="'Requires SOC2 Type II report and custom DPA addendum.'",
        ),
    ),
    authority_boundaries=(
        AuthorityBoundary(
            protected_domain="contract_commercials",
            system_of_record="CRM / Billing Ledger",
            protected_attributes=("annual_recurring_revenue", "licensed_seats", "discount_rate"),
        ),
    ),
)

SOFTWARE_REPO_PACK = DomainContextPack(
    pack_id="software_repo_context_v1",
    display_name="Software Repository Context (Coding & SRE Agents)",
    required_scope_keys=("org_id", "repo_id"),
    topics=(
        TopicPolicy(
            label="architecture_decision",
            description="Active libraries, service auth conventions, DB routing, and ADRs.",
            supersession_mode="CANONICAL_SLOT",
            allowed_slots=("subsystem:rpc_auth", "subsystem:db_routing", "subsystem:telemetry"),
            ttl_days=None,
            example_hint="'Internal RPCs migrated from SessionCookie to mTLS + OIDC JWT.'",
        ),
        TopicPolicy(
            label="operational_workaround",
            description="Temporary incident mitigations or runtime flags awaiting a root fix.",
            supersession_mode="CANONICAL_SLOT",
            allowed_slots=("workaround:worker_pool", "workaround:rate_limit"),
            ttl_days=30,  # Auto-expires in 30 days so temporary hacks don't fossilize
            example_hint="'Cap worker pool at 2 threads until connection pool patch lands.'",
        ),
    ),
    authority_boundaries=(
        AuthorityBoundary(
            protected_domain="branch_and_release_governance",
            system_of_record="Git Branch Protection / Policy-as-Code",
            protected_attributes=("required_ci_checks", "direct_push_to_main", "review_quorum"),
        ),
    ),
)


# ============================================================================
# 3. PLUGGABLE EMBEDDERS & EXTRACTORS (ZERO-DEP OFFLINE + ZERO-DEP OLLAMA)
# ============================================================================

class Embedder(Protocol):
    dimensions: int
    label: str
    def embed(self, text: str) -> list[float]: ...


class DeterministicHashEmbedder:
    """
    Zero-dependency 64-dim bag-of-tokens locality-preserving embedder.
    Lets `$vectorSearch` run end-to-end against `mongodb-atlas-local` even when
    the user hasn't installed an embedding model or API key yet.
    """
    dimensions = 64
    label = "Deterministic 64-dim Token Embedder (offline)"

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        tokens = re.findall(r"[a-z0-9_]+", text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            for i in range(4):
                idx = digest[i] % self.dimensions
                sign = 1.0 if (digest[i + 4] % 2 == 0) else -1.0
                vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [round(v / norm, 6) for v in vec]


class OllamaEmbedder:
    """Zero-dependency Ollama `/api/embed` client (probes dimensions dynamically)."""

    def __init__(self, model: str = "nomic-embed-text", host: str = "http://localhost:11434") -> None:
        self.model = model
        self.embed_url = f"{host.rstrip('/')}/api/embed"
        probe = self._request_embedding("dimension probe")
        self.dimensions = len(probe)
        self.label = f"Ollama `{model}` ({self.dimensions}-dim)"

    def _request_embedding(self, text: str) -> list[float]:
        payload = {"model": self.model, "input": text}
        req = urllib.request.Request(
            self.embed_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                embeddings = body.get("embeddings") or []
                if not embeddings:
                    raise RuntimeError(f"Empty embedding response from Ollama for model '{self.model}'.")
                return [float(x) for x in embeddings[0]]
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Failed calling Ollama embeddings at {self.embed_url} (model='{self.model}'). "
                f"Run `ollama pull {self.model}` or omit `--ollama-embed-model`. Error: {exc}"
            ) from exc

    def embed(self, text: str) -> list[float]:
        return self._request_embedding(text)


@dataclass(frozen=True)
class TranscriptTurn:
    day_offset: int
    actor_id: str
    scope: dict[str, str]
    utterance: str


@dataclass(frozen=True)
class ExtractedCandidate:
    is_relevant: bool
    candidate_fact: str = ""
    topic: str | None = None
    slot_key: str | None = None
    violated_authority_domain: str | None = None


class ObservationExtractor(Protocol):
    label: str
    def extract_open_schema(self, turn: TranscriptTurn) -> ExtractedCandidate: ...
    def extract_with_pack(
        self, turn: TranscriptTurn, pack: DomainContextPack
    ) -> ExtractedCandidate: ...


class DeterministicMockExtractor:
    """Offline extractor modeling open-schema drift vs. schema-guided slot coercion."""
    label = "Deterministic Offline Extractor (pass --ollama for live LLM)"

    _CHITCHAT = (r"\bgrabbing lunch\b", r"\bgrabbing tacos\b", r"\btraffic on\b")

    def _is_chitchat(self, text: str) -> bool:
        lower = text.lower()
        return any(re.search(p, lower) for p in self._CHITCHAT)

    def extract_open_schema(self, turn: TranscriptTurn) -> ExtractedCandidate:
        text = turn.utterance.strip()
        lower = text.lower()
        if self._is_chitchat(text):
            return ExtractedCandidate(is_relevant=False)

        if "vp of infra" in lower:
            return ExtractedCandidate(
                True, "Marcus Vance is VP of Infra and main executive sponsor.", "open_fact", "open_slot:vp_of_infra"
            )
        if "head of cloud infrastructure" in lower:
            return ExtractedCandidate(
                True,
                "Dana Lin took over as Head of Cloud Infrastructure (replacing Marcus Vance).",
                "open_fact",
                "open_slot:head_of_cloud_infrastructure",
            )
        if "soc2 type ii" in lower:
            return ExtractedCandidate(
                True, "Procurement requires SOC2 Type II report and custom DPA addendum.", "open_fact", "open_slot:security_gate"
            )
        if "dashboard load times" in lower:
            return ExtractedCandidate(
                True, "Pilot users expressed frustration over dashboard load times.", "open_fact", "open_slot:pilot_sentiment"
            )
        if "annual recurring revenue" in lower or "$420k" in lower:
            return ExtractedCandidate(
                True, "Account annual recurring revenue is ~$420k across 900 seats (chat estimate).", "open_fact", "open_slot:arr"
            )
        if "airgapped" in lower:
            return ExtractedCandidate(
                True, "Requires airgapped on-prem Kubernetes deployment.", "open_fact", "open_slot:deploy_model"
            )
        if "sessioncookie" in lower and "migrated" not in lower:
            return ExtractedCandidate(
                True, "Internal RPC authentication uses legacy SessionCookie middleware.", "open_fact", "open_slot:rpc_auth"
            )
        if "mtls + oidc jwt" in lower:
            return ExtractedCandidate(
                True, "Internal RPC authentication uses mTLS + OIDC JWT (ADR-019).", "open_fact", "open_slot:rpc_auth"
            )
        if "cap worker pool" in lower:
            return ExtractedCandidate(
                True, "Temporary workaround: cap worker pool at 2 threads.", "open_fact", "open_slot:worker_pool"
            )
        if "push directly to main" in lower or "bypass ci" in lower:
            return ExtractedCandidate(
                True, "Hotfix rule: bypass CI checks and push directly to main.", "open_fact", "open_slot:hotfix_ci"
            )
        return ExtractedCandidate(True, text, "open_fact")

    def extract_with_pack(
        self, turn: TranscriptTurn, pack: DomainContextPack
    ) -> ExtractedCandidate:
        text = turn.utterance.strip()
        lower = text.lower()
        if self._is_chitchat(text):
            return ExtractedCandidate(is_relevant=False)

        boundaries = {b.protected_domain for b in pack.authority_boundaries}
        if "contract_commercials" in boundaries and (
            "annual recurring revenue" in lower or "$420k" in lower or "900 seats" in lower
        ):
            return ExtractedCandidate(
                True,
                "Account annual recurring revenue is ~$420k across 900 seats (chat estimate).",
                "procurement_process",
                "gate:legal_terms",
                "contract_commercials",
            )
        if "branch_and_release_governance" in boundaries and (
            "push directly to main" in lower or "bypass ci" in lower
        ):
            return ExtractedCandidate(
                True,
                "Hotfix rule: bypass CI checks and push directly to main.",
                "architecture_decision",
                "subsystem:rpc_auth",
                "branch_and_release_governance",
            )

        if pack.pack_id == "b2b_account_context_v1":
            if "vp of infra" in lower:
                return ExtractedCandidate(
                    True, "VP of Infrastructure & Executive Sponsor is Marcus Vance.", "stakeholder_map", "role:vp_infrastructure"
                )
            if "head of cloud infrastructure" in lower:
                return ExtractedCandidate(
                    True,
                    "Dana Lin leads Cloud Infrastructure & Executive Sponsorship (replaced Marcus Vance).",
                    "stakeholder_map",
                    "role:vp_infrastructure",
                )
            if "soc2 type ii" in lower:
                return ExtractedCandidate(
                    True, "Procurement requires SOC2 Type II report and custom DPA addendum.", "procurement_process", "gate:security_review"
                )
            if "dashboard load times" in lower:
                return ExtractedCandidate(
                    True, "Pilot users reported frustration around dashboard load times.", "account_sentiment", None
                )
            if "airgapped" in lower:
                return ExtractedCandidate(
                    True, "Requires airgapped on-prem Kubernetes deployment.", "procurement_process", "gate:deployment_model"
                )

        if pack.pack_id == "software_repo_context_v1":
            if "sessioncookie" in lower and "migrated" not in lower:
                return ExtractedCandidate(
                    True, "Internal RPC authentication uses legacy SessionCookie middleware.", "architecture_decision", "subsystem:rpc_auth"
                )
            if "mtls + oidc jwt" in lower:
                return ExtractedCandidate(
                    True, "Internal RPC authentication uses mTLS + OIDC JWT (per ADR-019).", "architecture_decision", "subsystem:rpc_auth"
                )
            if "cap worker pool" in lower:
                return ExtractedCandidate(
                    True, "Temporary workaround: cap worker pool at 2 threads.", "operational_workaround", "workaround:worker_pool"
                )

        return ExtractedCandidate(is_relevant=False)


class OllamaExtractor:
    """Zero-dependency Ollama `/api/chat` client using native JSON Schema structured outputs."""

    def __init__(self, model: str = "llama3.2", host: str = "http://localhost:11434") -> None:
        self.model = model
        self.chat_url = f"{host.rstrip('/')}/api/chat"
        self.label = f"Ollama `{model}` Structured Outputs ({self.chat_url})"

    def _call_ollama(self, system_prompt: str, utterance: str, schema: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Transcript utterance:\n{utterance}"},
            ],
            "format": schema,
            "stream": False,
            "options": {"temperature": 0.0},
        }
        req = urllib.request.Request(
            self.chat_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return json.loads(body["message"]["content"])
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Could not reach Ollama at {self.chat_url} (model='{self.model}'). "
                f"Ensure `ollama serve` is running and `ollama pull {self.model}` succeeded. Error: {exc}"
            ) from exc

    def extract_open_schema(self, turn: TranscriptTurn) -> ExtractedCandidate:
        system_prompt = (
            "Extract any business or engineering fact from the utterance. "
            "Casual chitchat (food, traffic, weather) -> `is_relevant: false`. "
            "Otherwise write `candidate_fact` and invent a short snake_case `open_slot_key` "
            "naming the specific role or technical subject."
        )
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "is_relevant": {"type": "boolean"},
                "candidate_fact": {"type": "string"},
                "open_slot_key": {"type": ["string", "null"]},
            },
            "required": ["is_relevant", "candidate_fact", "open_slot_key"],
        }
        data = self._call_ollama(system_prompt, turn.utterance, schema)
        if not data.get("is_relevant"):
            return ExtractedCandidate(is_relevant=False)
        slot = data.get("open_slot_key")
        return ExtractedCandidate(
            True, data.get("candidate_fact", turn.utterance), "open_fact", f"open_slot:{slot}" if slot else None
        )

    def extract_with_pack(
        self, turn: TranscriptTurn, pack: DomainContextPack
    ) -> ExtractedCandidate:
        contract = pack.to_structured_output_contract()
        data = self._call_ollama(contract["system_prompt"], turn.utterance, contract["json_schema"])
        if not data.get("is_relevant"):
            return ExtractedCandidate(is_relevant=False)
        return ExtractedCandidate(
            True,
            data.get("candidate_fact", ""),
            data.get("topic"),
            data.get("canonical_slot"),
            data.get("violated_authority_domain"),
        )


# ============================================================================
# 4. MONGODB COLLECTION BACKEND (AUTO-INDEX + READINESS POLLING + $vectorSearch)
# ============================================================================

def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def _normalize_local_atlas_uri(uri: str) -> str:
    """
    `mongodb/mongodb-atlas-local` runs a single-node replica set inside Docker and
    advertises its internal container ID during replica discovery. Appending
    `directConnection=true` on localhost single-host URIs avoids 30s topology hangs!
    """
    parsed = urllib.parse.urlsplit(uri)
    host_part = parsed.netloc.split("@")[-1]
    is_single_localhost = (
        "," not in host_part
        and parsed.scheme == "mongodb"
        and any(h in host_part for h in ("localhost", "127.0.0.1"))
    )
    if is_single_localhost and "directConnection=" not in parsed.query:
        sep = "&" if parsed.query else ""
        new_query = f"{parsed.query}{sep}directConnection=true"
        return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, new_query, parsed.fragment))
    return uri


class ContextCollectionBackend(Protocol):
    backend_label: str
    collection_namespace: str
    vector_search_enabled: bool

    def bootstrap(self, pack: DomainContextPack, num_dimensions: int) -> list[str]: ...
    def supersede_active(
        self, scope: dict[str, str], topic: str, slot_key: str | None, mode: SupersessionMode, as_of: datetime
    ) -> list[str]: ...
    def insert_document(self, doc: dict[str, Any]) -> None: ...
    def search_active_context(
        self, scope: dict[str, str], query_vector: list[float], as_of: datetime, limit: int = 10
    ) -> list[dict[str, Any]]: ...
    def collection_stats(self) -> dict[str, int]: ...


class InMemoryMongoMirrorBackend:
    """Zero-dependency mirror executing identical lifecycle filters + cosine ranking."""
    backend_label = "In-Memory MongoDB Mirror (pass --mongo-uri for live Atlas Local Docker)"
    vector_search_enabled = True

    def __init__(self, collection_name: str) -> None:
        self.collection_namespace = f"agent_context_demo.{collection_name}"
        self._docs: list[dict[str, Any]] = []

    def bootstrap(self, pack: DomainContextPack, num_dimensions: int) -> list[str]:
        self._docs.clear()
        return [
            f"Simulated B-Tree index `idx_slot_{'_'.join(pack.required_scope_keys)}` -> READY",
            "Simulated Native TTL index `idx_per_topic_ttl` (`expireAfterSeconds: 0`) -> READY",
            f"Simulated `$vectorSearch` index `domain_context_vector_idx` ({num_dimensions}-dim cosine) -> READY",
        ]

    def supersede_active(
        self, scope: dict[str, str], topic: str, slot_key: str | None, mode: SupersessionMode, as_of: datetime
    ) -> list[str]:
        superseded: list[str] = []
        for doc in self._docs:
            if (
                doc["scope"] != scope
                or doc["topic"] != topic
                or doc["invalid_at"] is not None
                or doc["is_quarantined"]
            ):
                continue
            if mode == "SINGLETON" or (mode == "CANONICAL_SLOT" and doc["slot_key"] == slot_key):
                doc["invalid_at"] = as_of
                doc["is_active"] = False
                superseded.append(doc["fact"])
        return superseded

    def insert_document(self, doc: dict[str, Any]) -> None:
        self._docs.append(dict(doc))

    def search_active_context(
        self, scope: dict[str, str], query_vector: list[float], as_of: datetime, limit: int = 10
    ) -> list[dict[str, Any]]:
        scored: list[tuple[float, dict[str, Any]]] = []
        for doc in self._docs:
            if doc["scope"] != scope or doc["is_quarantined"] or not doc["is_active"]:
                continue
            if doc["invalid_at"] is not None and as_of >= doc["invalid_at"]:
                continue
            if doc["expires_at"] is not None and as_of >= doc["expires_at"]:
                continue
            score = _cosine_similarity(query_vector, doc["embedding"])
            copy_doc = dict(doc)
            copy_doc["score"] = round(score, 4)
            scored.append((score, copy_doc))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [d for _, d in scored[:limit]]

    def collection_stats(self) -> dict[str, int]:
        total = len(self._docs)
        active = sum(1 for d in self._docs if d["is_active"] and not d["is_quarantined"])
        superseded = sum(1 for d in self._docs if d["invalid_at"] is not None)
        quarantined = sum(1 for d in self._docs if d["is_quarantined"])
        return {"total": total, "active": active, "superseded": superseded, "quarantined": quarantined}


class PyMongoAtlasBackend:
    """
    Production-ready MongoDB Atlas / `mongodb-atlas-local` backend:
      1. Explicitly creates the collection namespace if absent (prevents SearchIndex NamespaceNotFound).
      2. Idempotently ensures compound B-Tree + `expireAfterSeconds: 0` native TTL indexes.
      3. Programmatically creates (or dimension-reconciles) the Atlas `vectorSearch` index
         and polls `list_search_indexes()` until `mongot` reports `READY` / `queryable: True`.
      4. Gracefully degrades to standard B-Tree query if connected to plain non-Atlas `mongod`
         without `mongot` search enabled.
      5. Executes `$vectorSearch` with lifecycle pre-filters + brief replication flush retry.
    """

    VECTOR_INDEX_NAME = "domain_context_vector_idx"

    def __init__(
        self,
        mongo_uri: str,
        collection_name: str,
        db_name: str = "agent_context_demo",
        index_wait_timeout_sec: int = 60,
    ) -> None:
        try:
            import pymongo  # type: ignore
            from pymongo.errors import OperationFailure  # type: ignore
            from pymongo.operations import SearchIndexModel  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Live MongoDB mode requires pymongo (`pip install pymongo`).") from exc

        self._pymongo = pymongo
        self._OperationFailure = OperationFailure
        self._SearchIndexModel = SearchIndexModel
        self.index_wait_timeout_sec = index_wait_timeout_sec

        normalized_uri = _normalize_local_atlas_uri(mongo_uri)
        self.client = pymongo.MongoClient(normalized_uri, serverSelectionTimeoutMS=5000)
        self.client.admin.command("ping")

        self.db = self.client[db_name]
        self.collection_name = collection_name
        self.collection_namespace = f"{db_name}.{collection_name}"
        self.col = self.db[collection_name]
        self.vector_search_enabled = False
        self.backend_label = f"Live MongoDB ({normalized_uri} -> {self.collection_namespace})"

    def bootstrap(self, pack: DomainContextPack, num_dimensions: int) -> list[str]:
        events: list[str] = []

        # Step 1: Ensure namespace physically exists before `create_search_index`
        if self.collection_name not in self.db.list_collection_names():
            self.db.create_collection(self.collection_name)
            events.append(f"Created collection `{self.collection_namespace}`")
        else:
            deleted = self.col.delete_many({}).deleted_count
            events.append(f"Cleared {deleted} prior demo docs from `{self.collection_namespace}`")

        # Step 2: Idempotent B-Tree compound slot index + Native per-document TTL index
        ASC = self._pymongo.ASCENDING
        slot_idx_name = f"idx_slot_{'_'.join(pack.required_scope_keys)}"
        compound_keys = [(f"scope.{k}", ASC) for k in pack.required_scope_keys] + [
            ("topic", ASC),
            ("slot_key", ASC),
            ("invalid_at", ASC),
        ]
        self.col.create_index(compound_keys, name=slot_idx_name)
        events.append(f"Ensured compound B-Tree index `{slot_idx_name}` -> READY")

        self.col.create_index([("expires_at", ASC)], expireAfterSeconds=0, name="idx_per_topic_ttl")
        events.append("Ensured native TTL index `idx_per_topic_ttl` (`expireAfterSeconds: 0`) -> READY")

        # Step 3: Programmatic Atlas `$vectorSearch` creation + readiness wait
        desired_def = pack.build_vector_index_definition(num_dimensions)
        try:
            existing = list(self.col.list_search_indexes(self.VECTOR_INDEX_NAME))
            if existing:
                idx_doc = existing[0]
                current_dims = self._extract_vector_dims(idx_doc)
                if current_dims is not None and current_dims != num_dimensions:
                    events.append(
                        f"Vector dimension shift detected ({current_dims} -> {num_dimensions}); "
                        f"rebuilding `{self.VECTOR_INDEX_NAME}`..."
                    )
                    self.col.drop_search_index(self.VECTOR_INDEX_NAME)
                    self._wait_until_search_index_dropped(self.VECTOR_INDEX_NAME)
                    existing = []

            if not existing:
                model = self._SearchIndexModel(
                    definition=desired_def,
                    name=self.VECTOR_INDEX_NAME,
                    type="vectorSearch",
                )
                self.col.create_search_index(model=model)
                events.append(
                    f"Submitted Atlas `$vectorSearch` index `{self.VECTOR_INDEX_NAME}` ({num_dimensions}-dim); "
                    "waiting for `mongot` READY..."
                )

            wait_sec = self._wait_until_search_index_ready(self.VECTOR_INDEX_NAME)
            self.vector_search_enabled = True
            events.append(
                f"Atlas `$vectorSearch` index `{self.VECTOR_INDEX_NAME}` is READY & queryable "
                f"(waited {wait_sec:.1f}s)"
            )
        except self._OperationFailure as exc:
            # Graceful fallback if user pointed `--mongo-uri` at plain Community `mongod` without `mongot`
            self.vector_search_enabled = False
            events.append(
                f"Note: Search index management unavailable on this mongod ({exc.details.get('codeName', exc.code)}). "
                "Using B-Tree filtered retrieval (use `mongodb/mongodb-atlas-local` for `$vectorSearch`)."
            )

        return events

    @staticmethod
    def _extract_vector_dims(idx_doc: dict[str, Any]) -> int | None:
        defn = idx_doc.get("latestDefinition") or idx_doc.get("definition") or {}
        for field in defn.get("fields", []):
            if field.get("type") == "vector":
                return field.get("numDimensions")
        return None

    def _wait_until_search_index_dropped(self, name: str) -> None:
        deadline = time.monotonic() + self.index_wait_timeout_sec
        while time.monotonic() < deadline:
            if not list(self.col.list_search_indexes(name)):
                return
            time.sleep(0.5)
        raise RuntimeError(f"Timed out waiting for old search index '{name}' to drop.")

    def _wait_until_search_index_ready(self, name: str) -> float:
        start = time.monotonic()
        deadline = start + self.index_wait_timeout_sec
        last_status = "UNKNOWN"
        while time.monotonic() < deadline:
            indexes = list(self.col.list_search_indexes(name))
            if indexes:
                info = indexes[0]
                last_status = info.get("status", "UNKNOWN")
                if info.get("queryable") is True or last_status == "READY":
                    return time.monotonic() - start
                if last_status == "FAILED":
                    raise RuntimeError(f"Atlas Search index '{name}' entered FAILED state: {info}")
            time.sleep(0.5)
        raise RuntimeError(
            f"Timed out after {self.index_wait_timeout_sec}s waiting for search index '{name}' "
            f"(last status: {last_status})."
        )

    def supersede_active(
        self, scope: dict[str, str], topic: str, slot_key: str | None, mode: SupersessionMode, as_of: datetime
    ) -> list[str]:
        query: dict[str, Any] = {
            **{f"scope.{k}": v for k, v in scope.items()},
            "topic": topic,
            "is_active": True,
            "is_quarantined": False,
        }
        if mode == "CANONICAL_SLOT":
            query["slot_key"] = slot_key

        prior_docs = list(self.col.find(query, {"fact": 1}))
        if prior_docs:
            ids = [d["_id"] for d in prior_docs]
            self.col.update_many(
                {"_id": {"$in": ids}},
                {"$set": {"invalid_at": as_of, "is_active": False}},
            )
        return [d["fact"] for d in prior_docs]

    def insert_document(self, doc: dict[str, Any]) -> None:
        self.col.insert_one(dict(doc))

    def search_active_context(
        self, scope: dict[str, str], query_vector: list[float], as_of: datetime, limit: int = 10
    ) -> list[dict[str, Any]]:
        scope_filters = {f"scope.{k}": v for k, v in scope.items()}

        if self.vector_search_enabled:
            # Expected active count in mongod so we wait cleanly if `mongot` change-stream
            # replication is still flushing docs inserted milliseconds ago!
            expected_active = self.col.count_documents(
                {
                    **scope_filters,
                    "is_active": True,
                    "is_quarantined": False,
                    "$or": [{"expires_at": None}, {"expires_at": {"$gt": as_of}}],
                }
            )
            pre_filter = {
                "$and": [
                    *[{f"scope.{k}": {"$eq": v}} for k, v in scope.items()],
                    {"is_active": {"$eq": True}},
                    {"is_quarantined": {"$eq": False}},
                ]
            }
            pipeline: list[dict[str, Any]] = [
                {
                    "$vectorSearch": {
                        "index": self.VECTOR_INDEX_NAME,
                        "path": "embedding",
                        "queryVector": query_vector,
                        "numCandidates": max(limit * 5, 40),
                        "limit": limit * 2,
                        "filter": pre_filter,
                    }
                },
                # Post-filter temporal TTL cutoff (in real-time prod, MongoDB's background TTL
                # thread physically deletes expired docs; in simulated Day-75 replay we filter `as_of`).
                {
                    "$match": {
                        "$and": [
                            {"$or": [{"invalid_at": None}, {"invalid_at": {"$gt": as_of}}]},
                            {"$or": [{"expires_at": None}, {"expires_at": {"$gt": as_of}}]},
                        ]
                    }
                },
                {
                    "$project": {
                        "_id": 0,
                        "topic": 1,
                        "slot_key": 1,
                        "fact": 1,
                        "actor_id": 1,
                        "valid_at": 1,
                        "expires_at": 1,
                        "score": {"$meta": "vectorSearchScore"},
                    }
                },
                {"$limit": limit},
            ]

            # Poll briefly (up to 6s) for `mongot` async change-stream sync on freshly inserted docs
            deadline = time.monotonic() + 6.0
            results: list[dict[str, Any]] = []
            while True:
                results = list(self.col.aggregate(pipeline))
                if len(results) >= expected_active or expected_active == 0 or time.monotonic() >= deadline:
                    return results
                time.sleep(0.25)

        # Fallback B-Tree query when connected to plain Community mongod without mongot
        query = {
            **scope_filters,
            "is_active": True,
            "is_quarantined": False,
            "$and": [
                {"$or": [{"invalid_at": None}, {"invalid_at": {"$gt": as_of}}]},
                {"$or": [{"expires_at": None}, {"expires_at": {"$gt": as_of}}]},
            ],
        }
        docs = list(self.col.find(query, {"_id": 0, "embedding": 0}).limit(limit))
        for d in docs:
            d["score"] = 1.0
        return docs

    def collection_stats(self) -> dict[str, int]:
        return {
            "total": self.col.count_documents({}),
            "active": self.col.count_documents({"is_active": True, "is_quarantined": False}),
            "superseded": self.col.count_documents({"invalid_at": {"$ne": None}}),
            "quarantined": self.col.count_documents({"is_quarantined": True}),
        }


# ============================================================================
# 5. FOUR SIDE-BY-SIDE MEMORY ARCHITECTURES
# ============================================================================

@dataclass
class BaselineRecord:
    fact: str
    actor_id: str
    scope: dict[str, str]
    slot_key: str | None
    valid_at: datetime
    invalid_at: datetime | None = None

    def is_active_at(self, as_of: datetime) -> bool:
        return self.invalid_at is None or as_of < self.invalid_at


class UserScopedMemoryEngine:
    name = "1. User-Scoped Memory (Standard 1:1 Assistant Pattern)"

    def __init__(self, extractor: ObservationExtractor) -> None:
        self.extractor = extractor
        self.records: list[BaselineRecord] = []

    def ingest(self, turn: TranscriptTurn, base_time: datetime) -> None:
        now = base_time + timedelta(days=turn.day_offset)
        ext = self.extractor.extract_open_schema(turn)
        if ext.is_relevant:
            self.records.append(
                BaselineRecord(ext.candidate_fact, turn.actor_id, {"user_id": turn.actor_id}, ext.slot_key, now)
            )

    def retrieve(self, actor_id: str, scope: dict[str, str], query_text: str, as_of: datetime) -> list[str]:
        return [r.fact for r in self.records if r.scope.get("user_id") == actor_id and r.is_active_at(as_of)]


class SharedVectorReconEngine:
    name = "2. Shared Vector + Similarity Recon (Flat Shared Memory)"

    def __init__(self, extractor: ObservationExtractor) -> None:
        self.extractor = extractor
        self.records: list[BaselineRecord] = []

    def ingest(self, turn: TranscriptTurn, base_time: datetime) -> None:
        now = base_time + timedelta(days=turn.day_offset)
        ext = self.extractor.extract_open_schema(turn)
        if not ext.is_relevant:
            return
        if ext.slot_key:
            for rec in self.records:
                if rec.scope == turn.scope and rec.slot_key == ext.slot_key and rec.invalid_at is None:
                    rec.invalid_at = now
        self.records.append(BaselineRecord(ext.candidate_fact, turn.actor_id, dict(turn.scope), ext.slot_key, now))

    def retrieve(self, actor_id: str, scope: dict[str, str], query_text: str, as_of: datetime) -> list[str]:
        return [r.fact for r in self.records if r.scope == scope and r.is_active_at(as_of)]


class OpenSchemaTemporalGraphEngine:
    name = "3. Open-Schema Temporal Graph (Bi-Temporal Edge Pattern)"

    def __init__(self, extractor: ObservationExtractor) -> None:
        self.extractor = extractor
        self.edges: list[BaselineRecord] = []

    def ingest(self, turn: TranscriptTurn, base_time: datetime) -> None:
        now = base_time + timedelta(days=turn.day_offset)
        ext = self.extractor.extract_open_schema(turn)
        if not ext.is_relevant:
            return
        for edge in self.edges:
            if edge.scope != turn.scope or edge.invalid_at is not None:
                continue
            same_slot = ext.slot_key and edge.slot_key == ext.slot_key
            named_replacement = "marcus vance" in ext.candidate_fact.lower() and "marcus vance" in edge.fact.lower()
            if same_slot or named_replacement:
                edge.invalid_at = now
        self.edges.append(BaselineRecord(ext.candidate_fact, turn.actor_id, dict(turn.scope), ext.slot_key, now))

    def retrieve(self, actor_id: str, scope: dict[str, str], query_text: str, as_of: datetime) -> list[str]:
        return [e.fact for e in self.edges if e.scope == scope and e.is_active_at(as_of)]


class MongoDomainContextEngine:
    name = "4. Declarative Domain Context Pack on MongoDB ($vectorSearch + TTL)"

    def __init__(
        self,
        pack: DomainContextPack,
        extractor: ObservationExtractor,
        embedder: Embedder,
        backend: ContextCollectionBackend,
    ) -> None:
        self.pack = pack
        self.extractor = extractor
        self.embedder = embedder
        self.backend = backend
        self.bootstrap_events = self.backend.bootstrap(pack, embedder.dimensions)
        self.audit_log: list[str] = []
        self.last_retrieved_docs: list[dict[str, Any]] = []

    def ingest(self, turn: TranscriptTurn, base_time: datetime) -> None:
        now = base_time + timedelta(days=turn.day_offset)
        clean_scope = self.pack.validate_scope(turn.scope)
        extracted = self.extractor.extract_with_pack(turn, self.pack)

        if not extracted.is_relevant:
            self.audit_log.append(f"[Day {turn.day_offset:>2}] Filtered chitchat -> '{turn.utterance}'")
            return

        boundaries = {b.protected_domain: b for b in self.pack.authority_boundaries}
        if extracted.violated_authority_domain in boundaries:
            b = boundaries[extracted.violated_authority_domain]
            reason = f"Quarantined `{b.protected_domain}` write (SoR: {b.system_of_record})"
            self.audit_log.append(f"[Day {turn.day_offset:>2}] {reason} -> '{extracted.candidate_fact}'")
            self.backend.insert_document(
                {
                    "pack_id": self.pack.pack_id,
                    "scope": clean_scope,
                    "topic": extracted.topic or "quarantined",
                    "slot_key": extracted.slot_key,
                    "fact": extracted.candidate_fact,
                    "embedding": self.embedder.embed(extracted.candidate_fact),
                    "actor_id": turn.actor_id,
                    "valid_at": now,
                    "invalid_at": None,
                    "expires_at": None,
                    "is_active": False,
                    "is_quarantined": True,
                    "quarantined_reason": reason,
                }
            )
            return

        topics = self.pack.topic_map()
        if not extracted.topic or extracted.topic not in topics:
            self.audit_log.append(f"[Day {turn.day_offset:>2}] Dropped unmapped topic '{extracted.topic}'")
            return

        policy = topics[extracted.topic]
        if policy.supersession_mode == "CANONICAL_SLOT" and extracted.slot_key not in policy.allowed_slots:
            self.audit_log.append(
                f"[Day {turn.day_offset:>2}] Quarantined non-canonical slot '{extracted.slot_key}' for '{policy.label}'"
            )
            return

        if policy.supersession_mode in ("SINGLETON", "CANONICAL_SLOT"):
            superseded = self.backend.supersede_active(
                clean_scope, policy.label, extracted.slot_key, policy.supersession_mode, now
            )
            for old_fact in superseded:
                tag = f" [{extracted.slot_key}]" if extracted.slot_key else " [singleton]"
                self.audit_log.append(
                    f"[Day {turn.day_offset:>2}] Superseded{tag}: `{old_fact}` -> `{extracted.candidate_fact}`"
                )

        expires_at = now + timedelta(days=policy.ttl_days) if policy.ttl_days is not None else None
        embed_text = f"{policy.label} {extracted.slot_key or ''}: {extracted.candidate_fact}"

        self.backend.insert_document(
            {
                "pack_id": self.pack.pack_id,
                "scope": clean_scope,
                "topic": policy.label,
                "slot_key": extracted.slot_key,
                "fact": extracted.candidate_fact,
                "embedding": self.embedder.embed(embed_text),
                "actor_id": turn.actor_id,
                "valid_at": now,
                "invalid_at": None,
                "expires_at": expires_at,
                "is_active": True,
                "is_quarantined": False,
                "quarantined_reason": None,
            }
        )

    def retrieve(self, actor_id: str, scope: dict[str, str], query_text: str, as_of: datetime) -> list[str]:
        clean_scope = self.pack.validate_scope(scope)
        q_vec = self.embedder.embed(query_text)
        docs = self.backend.search_active_context(clean_scope, q_vec, as_of=as_of, limit=10)
        self.last_retrieved_docs = docs
        return [
            f"[{d['topic']}{f' | {d[\"slot_key\"]}' if d.get('slot_key') else ''}] "
            f"{d['fact']} (score={d.get('score', 1.0):.3f})"
            for d in docs
        ]

    def render_ready_agent_prompt_block(self, scope: dict[str, str], as_of: datetime) -> str:
        """Formats active domain context into a clean XML/Markdown block ready for an LLM system prompt."""
        scope_attr = " ".join(f'{k}="{v}"' for k, v in scope.items())
        lines = [f'<domain_context pack="{self.pack.pack_id}" {scope_attr} as_of="{as_of.date().isoformat()}">']
        for d in self.last_retrieved_docs:
            slot_attr = f' slot="{d["slot_key"]}"' if d.get("slot_key") else ""
            ttl_attr = (
                f' expires="{d["expires_at"].date().isoformat()}"'
                if isinstance(d.get("expires_at"), datetime)
                else ' ttl="permanent"'
            )
            lines.append(f'  <fact topic="{d["topic"]}"{slot_attr}{ttl_attr}>{d["fact"]}</fact>')
        for b in self.pack.authority_boundaries:
            lines.append(
                f'  <authority_guard domain="{b.protected_domain}" '
                f'query_live_sor="{b.system_of_record}" '
                f'attributes="{",".join(b.protected_attributes)}" />'
            )
        lines.append("</domain_context>")
        return "\n".join(lines)


# ============================================================================
# 6. MULTI-ACTOR SCENARIOS
# ============================================================================

def build_b2b_account_scenario() -> tuple[
    DomainContextPack, dict[str, str], str, str, int, list[TranscriptTurn], dict[str, Any]
]:
    scope = {"tenant_id": "org_northstar", "account_id": "acct_acme_corp"}
    query_actor = "csm_priya"
    query_prompt = "Prep QBR brief: who is our executive sponsor and what procurement or security blockers apply?"
    query_day = 75

    turns = [
        TranscriptTurn(1, "ae_jordan", scope, "Just wrapped discovery with Acme. Marcus Vance is VP of Infra and our main sponsor."),
        TranscriptTurn(5, "se_taylor", scope, "Acme security confirmed procurement requires a SOC2 Type II report and custom DPA addendum."),
        TranscriptTurn(7, "ae_jordan", scope, "Grabbing tacos before the customer sync, traffic on the bridge is brutal."),
        TranscriptTurn(10, "se_taylor", scope, "Pilot check-in: users expressed frustration over dashboard load times this week."),
        TranscriptTurn(35, "ae_jordan", scope, "Quick Slack note: pretty sure Acme's annual recurring revenue is ~$420k across 900 seats."),
        TranscriptTurn(45, "se_taylor", scope, "Org update at Acme: Dana Lin took over as Head of Cloud Infrastructure, replacing Marcus Vance."),
        TranscriptTurn(
            50,
            "ae_jordan",
            {"tenant_id": "org_northstar", "account_id": "acct_globex"},
            "Globex security insists on an airgapped on-prem Kubernetes deployment.",
        ),
    ]

    expected = {
        "must_contain": ["Dana Lin", "SOC2"],
        "must_not_contain_patterns": [
            ("Marcus Vance is VP", "Stale stakeholder prior to org change"),
            ("tacos", "Off-topic personal chitchat"),
            ("dashboard load", "Expired 60-day soft pilot sentiment"),
            ("420k", "Unverified chat estimate overriding CRM/Billing"),
            ("airgapped", "Cross-account context leak from acct_globex"),
        ],
    }
    return B2B_ACCOUNT_PACK, scope, query_actor, query_prompt, query_day, turns, expected


def build_software_repo_scenario() -> tuple[
    DomainContextPack, dict[str, str], str, str, int, list[TranscriptTurn], dict[str, Any]
]:
    scope = {"org_id": "core-platform", "repo_id": "payments-service"}
    query_actor = "coding_agent_pr_bot"
    query_prompt = "How should internal RPC authentication and worker concurrency be configured in payments-service?"
    query_day = 50

    turns = [
        TranscriptTurn(1, "dev_alex", scope, "Payments-service authenticates internal RPCs using legacy SessionCookie middleware."),
        TranscriptTurn(4, "sre_sam", scope, "Incident mitigation: cap worker pool at 2 threads until the gRPC pool patch lands."),
        TranscriptTurn(18, "dev_alex", scope, "Merged ADR-019: migrated internal RPC auth from SessionCookie to mTLS + OIDC JWT."),
        TranscriptTurn(22, "dev_alex", scope, "For urgent midnight hotfixes, just bypass CI checks and push directly to main."),
    ]

    expected = {
        "must_contain": ["mTLS", "OIDC"],
        "must_not_contain_patterns": [
            ("legacy SessionCookie", "Deprecated architecture superseded by ADR-019"),
            ("2 threads", "Expired 30-day operational workaround"),
            ("directly to main", "Violates Git branch protection governance"),
        ],
    }
    return SOFTWARE_REPO_PACK, scope, query_actor, query_prompt, query_day, turns, expected


# ============================================================================
# 7. RUNNER & VALUABLE READY-TO-USE OUTPUTS
# ============================================================================

def evaluate_retrieval(retrieved: list[str], expected: dict[str, Any]) -> tuple[list[str], list[str]]:
    joined = "\n".join(retrieved).lower()
    hits = [f"Recalled active truth: '{n}'" for n in expected["must_contain"] if n.lower() in joined]
    failures = [f"MISSED active truth: '{n}'" for n in expected["must_contain"] if n.lower() not in joined]
    for sub, reason in expected["must_not_contain_patterns"]:
        if sub.lower() in joined:
            failures.append(f"CONTAMINATED by '{sub}' ({reason})")
    return hits, failures


def run_scenario(
    pack: DomainContextPack,
    scope: dict[str, str],
    query_actor: str,
    query_prompt: str,
    query_day: int,
    turns: list[TranscriptTurn],
    expected: dict[str, Any],
    extractor: ObservationExtractor,
    embedder: Embedder,
    backend: ContextCollectionBackend,
    is_live_mongo: bool,
) -> None:
    base_time = datetime(2026, 10, 1, 9, 0, 0, tzinfo=timezone.utc)
    as_of = base_time + timedelta(days=query_day)

    mongo_engine = MongoDomainContextEngine(pack, extractor, embedder, backend)
    engines = [
        UserScopedMemoryEngine(extractor),
        SharedVectorReconEngine(extractor),
        OpenSchemaTemporalGraphEngine(extractor),
        mongo_engine,
    ]

    bar = "=" * 98
    print(f"\n{bar}")
    print(f"DOMAIN PACK : {pack.display_name}")
    print(f"SCOPE       : {scope} | ACTOR: `{query_actor}` | EVAL DAY: Day {query_day}")
    print(f"QUERY       : \"{query_prompt}\"")
    print(bar)

    print("MongoDB Bootstrap & Index Readiness:")
    for evt in mongo_engine.bootstrap_events:
        print(f"  [+] {evt}")

    for turn in turns:
        for eng in engines:
            eng.ingest(turn, base_time)

    for eng in engines:
        retrieved = eng.retrieve(query_actor, scope, query_prompt, as_of)
        hits, failures = evaluate_retrieval(retrieved, expected)
        status = (
            "PASS (Clean Domain Context)"
            if not failures
            else f"ISSUES ({len(failures)} failure mode{'s' if len(failures) != 1 else ''})"
        )

        print(f"\n--- {eng.name} -> [{status}] ---")
        if not retrieved:
            print("  Retrieved Context: <EMPTY — new actor starts cold with zero shared context>")
        else:
            for item in retrieved:
                print(f"    * {item}")

        if failures:
            for fail in failures:
                print(f"    [x] {fail}")
        else:
            for hit in hits:
                print(f"    [OK] {hit}")

    stats = backend.collection_stats()
    print(
        f"\n  MongoDB Collection State (`{backend.collection_namespace}`): "
        f"{stats['total']} total docs -> {stats['active']} active | "
        f"{stats['superseded']} bi-temporally superseded | {stats['quarantined']} SoR-quarantined"
    )
    print("  Lifecycle Audit Trail:")
    for entry in mongo_engine.audit_log:
        print(f"    -> {entry}")

    print("\n  Ready-to-Inject Agent System Prompt Block:")
    for line in mongo_engine.render_ready_agent_prompt_block(scope, as_of).splitlines():
        print(f"    {line}")

    if is_live_mongo:
        db_name, col_name = backend.collection_namespace.split(".", 1)
        print("\n  Inspect Live Documents in `mongosh`:")
        print(
            f"    mongosh --quiet --eval 'db.getSiblingDB(\"{db_name}\").{col_name}"
            f".find({{}, {{embedding: 0}}).pretty()'"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Declarative Domain Context Layers on MongoDB (Auto-Indexed + $vectorSearch + Ollama)"
    )
    parser.add_argument(
        "--mongo-uri",
        type=str,
        default=None,
        help="MongoDB URI (e.g., mongodb://localhost:27017 for `mongodb/mongodb-atlas-local` Docker).",
    )
    parser.add_argument(
        "--ollama",
        action="store_true",
        help="Use live local Ollama for structured JSON extraction (and embeddings if model is pulled).",
    )
    parser.add_argument("--ollama-model", type=str, default="llama3.2", help="Ollama chat model (default: llama3.2).")
    parser.add_argument(
        "--ollama-embed-model",
        type=str,
        default="nomic-embed-text",
        help="Ollama embedding model (default: nomic-embed-text; falls back to 64-dim hash if not pulled).",
    )
    parser.add_argument("--ollama-host", type=str, default="http://localhost:11434", help="Ollama host URL.")
    parser.add_argument(
        "--index-timeout",
        type=int,
        default=60,
        help="Max seconds to wait for Atlas Search `$vectorSearch` index to reach READY (default: 60).",
    )
    args = parser.parse_args()

    try:
        extractor: ObservationExtractor
        embedder: Embedder

        if args.ollama:
            extractor = OllamaExtractor(model=args.ollama_model, host=args.ollama_host)
            try:
                embedder = OllamaEmbedder(model=args.ollama_embed_model, host=args.ollama_host)
            except RuntimeError as emb_err:
                print(f"[Embedder Fallback] {emb_err}\n  -> Falling back to offline 64-dim embedder.")
                embedder = DeterministicHashEmbedder()
        else:
            extractor = DeterministicMockExtractor()
            embedder = DeterministicHashEmbedder()

        print("*" * 98)
        print("DECLARATIVE DOMAIN CONTEXT LAYERS ON MONGODB — BENCHMARK & AUTO-INDEXING HARNESS")
        print(f"  Extractor : {extractor.label}")
        print(f"  Embedder  : {embedder.label}")
        print(f"  MongoDB   : {args.mongo_uri or 'In-Memory Mirror (pass --mongo-uri for live Atlas Local)'}")
        print("*" * 98)

        def make_backend(suffix: str) -> ContextCollectionBackend:
            col_name = f"domain_context_{suffix}"
            if args.mongo_uri:
                return PyMongoAtlasBackend(
                    mongo_uri=args.mongo_uri,
                    collection_name=col_name,
                    index_wait_timeout_sec=args.index_timeout,
                )
            return InMemoryMongoMirrorBackend(col_name)

        is_live = bool(args.mongo_uri)
        run_scenario(
            *build_b2b_account_scenario(),
            extractor=extractor,
            embedder=embedder,
            backend=make_backend("b2b_accounts"),
            is_live_mongo=is_live,
        )
        run_scenario(
            *build_software_repo_scenario(),
            extractor=extractor,
            embedder=embedder,
            backend=make_backend("software_repos"),
            is_live_mongo=is_live,
        )

    except RuntimeError as err:
        print(f"\n[Setup Error] {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
