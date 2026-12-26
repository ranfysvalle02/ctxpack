# ctxpack
Declarative Domain Context Layers on MongoDB (Auto-Indexed + $vectorSearch)

# Declarative Domain Context Layers on MongoDB

Move beyond 1:1 `user_id` assistant memory to shared, self-cleaning **Domain Context Layers** (B2B customer accounts, software repositories, clinical cases, operational incidents) backed by a single MongoDB collection.

`demo.py` is a self-contained reference implementation and benchmark harness comparing four agent memory architectures side-by-side—ranging from zero-dependency offline execution to a live local stack using **MongoDB Atlas Local (`$vectorSearch` + Native TTL)** and **Ollama structured outputs**.

---

## Why 1:1 Assistant Memory Breaks in Multi-Actor Domains

Standard AI memory libraries typically store flat facts keyed to a `user_id` and reconcile updates via vector similarity or open-schema entity graphs. In team and enterprise workflows, this commonly introduces five failure modes:

1. **Siloed Context:** An Account Executive logs a discovery insight, leaving the Customer Success Manager's agent starting cold on the same account.
2. **Synonym & Role Drift:** *"VP of Infra"* and *"Head of Cloud Infrastructure"* fail to supersede one another when the LLM invents slightly different open-schema slot names.
3. **Fossilized Workarounds:** Temporary incident mitigations (*"cap worker pool at 2 threads"*) or soft pilot sentiment linger indefinitely long after the root issue is resolved.
4. **System-of-Record Contamination:** Casual Slack estimates (*"pretty sure ARR is ~$420k"*) or rogue habits (*"just bypass CI and push to main"*) enter agent memory and override authoritative CRM, Billing, or Git governance truth.
5. **Cross-Scope Bleed:** Facts from `acct_globex` leak into `acct_acme_corp` without strict hierarchical pre-filtering.

---

## How Declarative Domain Context Packs Work

A `DomainContextPack` is a portable configuration primitive that compiles domain rules directly into **MongoDB indexes** and **LLM JSON Schema contracts**:

| Primitive | MongoDB Mechanism | What It Solves |
|---|---|---|
| **Hierarchical Scope** | Compound B-Tree prefix (`scope.tenant_id`, `scope.account_id`, ...) + `$vectorSearch` pre-filters | Strict multi-tenant & cross-account isolation with fast scoped lookups. |
| **Canonical Slots** | `supersession_mode="CANONICAL_SLOT"` + bi-temporal markers (`valid_at`, `invalid_at`, `is_active`) | Maps synonymous titles/subsystems into fixed slots (`role:vp_infrastructure`) for clean supersession while preserving audit history. |
| **Per-Topic Decay** | Native per-document TTL index (`expireAfterSeconds: 0` on `expires_at`) | Lets temporary workarounds expire in 30 days and soft sentiment decay in 60 days while structural decisions stay permanent. |
| **Authority Quarantine** | `AuthorityBoundary` (`is_quarantined: true`, `is_active: false`) + `<authority_guard />` prompt tags | Blocks conversational rumors from overriding CRM, Billing, or Git policy while recording an auditable quarantine trail. |

---

## Quickstart (3 Progressive Execution Modes)

Requires **Python 3.12+** (due to PEP 701 nested f-string syntax in `demo.py`; compatible with Python 3.10+ if the nested f-string in `retrieve()` is flattened).

### Mode 1: Instant Zero-Dependency Run (Stdlib Only)
Runs immediately with zero `pip` packages, Docker containers, or API keys using an in-memory MongoDB lifecycle mirror, a deterministic extractor, and a 64-dim locality-preserving token embedder.

```bash
python3 demo.py
```

### Mode 2: Live MongoDB Atlas Local (`$vectorSearch` + Native TTL)
Runs against a real local MongoDB Atlas container. `demo.py` automatically normalizes `directConnection=true` for single-node Docker discovery, creates compound B-Tree and native TTL indexes, builds the `$vectorSearch` index, and polls `mongot` until the index reports `READY`.

```bash
docker run -d --name atlas-local -p 27017:27017 mongodb/mongodb-atlas-local
pip install pymongo
python3 demo.py --mongo-uri mongodb://localhost:27017
```

### Mode 3: Full Local AI Stack (MongoDB Atlas Local + Live Ollama)
Swaps the deterministic mocks for live local LLM structured JSON extraction (`llama3.2`) and semantic embeddings (`nomic-embed-text`). If `demo.py` detects an embedding dimension shift (e.g., `64` -> `768`), it automatically drops, rebuilds, and awaits the updated `$vectorSearch` index.

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
python3 demo.py --mongo-uri mongodb://localhost:27017 --ollama
```

---

## CLI Reference

| Flag | Default | Description |
|---|---|---|
| `--mongo-uri` | `None` (In-Memory) | MongoDB connection URI (e.g., `mongodb://localhost:27017`). Degrades gracefully to B-Tree queries if pointed at non-Atlas `mongod` without `mongot`. |
| `--ollama` | `False` | Enable live Ollama `/api/chat` JSON Schema extraction and `/api/embed` vectors. |
| `--ollama-model` | `llama3.2` | Ollama chat model used for structured extraction. |
| `--ollama-embed-model` | `nomic-embed-text` | Ollama embedding model (falls back to the 64-dim hash embedder if unavailable). |
| `--ollama-host` | `http://localhost:11434` | Base URL for the local or remote Ollama server. |
| `--index-timeout` | `60` | Maximum seconds to wait for Atlas `$vectorSearch` index readiness. |

---

## Side-by-Side Benchmark Scenarios

`demo.py` replays multi-actor timelines across two vertical packs and evaluates retrieval quality at a future timestamp:

1. **B2B Customer Account Context (`b2b_account_context_v1` — Evaluated at Day 75)**
   * **Ingests:** AE & SE discovery notes, SOC2 procurement requirements, lunch/traffic chitchat, Day-10 dashboard load complaints (60-day TTL), an unverified Slack ARR rumor (`$420k`), an executive sponsor change (*Dana Lin* replacing *Marcus Vance*), and a note on a different customer (`acct_globex`).
   * **Evaluates:** Whether a newly assigned CSM (`csm_priya`) gets a clean QBR brief containing only active, non-expired, non-quarantined truth for `acct_acme_corp`.

2. **Software Repository Context (`software_repo_context_v1` — Evaluated at Day 50)**
   * **Ingests:** Legacy `SessionCookie` RPC auth notes, a temporary 2-thread worker pool incident cap (30-day TTL), ADR-019 migrating RPC auth to `mTLS + OIDC JWT`, and a developer suggesting bypassing CI to push hotfixes directly to `main`.
   * **Evaluates:** Whether an automated PR bot (`coding_agent_pr_bot`) recalls the active ADR while ignoring deprecated auth, expired incident workarounds, and CI-bypass instructions.

### Expected Architecture Comparison (Illustrative Offline Run)

| Memory Architecture | Shared Across Actors | Reconciles Role/Title Synonyms | Auto-Expires Stale Sentiment & Hacks | Blocks SoR / Governance Drift |
|---|---|---|---|---|
| **1. User-Scoped Memory** | No (Cold start) | No | No | No |
| **2. Shared Vector + Recon** | Yes | Partial (Misses drifted slot keys) | No | No |
| **3. Open-Schema Temporal Graph** | Yes | Partial (Entity-match dependent) | No | No |
| **4. MongoDB Domain Context Pack** | **Yes** | **Yes (Canonical Slots)** | **Yes (Per-Doc Native TTL)** | **Yes (Authority Quarantine)** |

---

## Prompt Injection Output Format

At retrieval time, `MongoDomainContextEngine.render_ready_agent_prompt_block()` compiles active facts alongside explicit System-of-Record routing guards ready to drop into an agent's system prompt:

```xml
<domain_context pack="b2b_account_context_v1" tenant_id="org_northstar" account_id="acct_acme_corp" as_of="2026-12-15">
  <fact topic="stakeholder_map" slot="role:vp_infrastructure" ttl="permanent">Dana Lin leads Cloud Infrastructure & Executive Sponsorship (replaced Marcus Vance).</fact>
  <fact topic="procurement_process" slot="gate:security_review" expires="2027-10-06">Procurement requires SOC2 Type II report and custom DPA addendum.</fact>
  <authority_guard domain="contract_commercials" query_live_sor="CRM / Billing Ledger" attributes="annual_recurring_revenue,licensed_seats,discount_rate" />
</domain_context>
```

---

## Defining Your Own Domain Pack

Add a new vertical (e.g., Clinical Case Handoffs, SRE Incident Channels, Wealth Management Households) by declaring a `DomainContextPack`:

```python
INCIDENT_PACK = DomainContextPack(
    pack_id="sre_incident_context_v1",
    display_name="SRE Incident Response Context",
    required_scope_keys=("org_id", "service_id", "incident_id"),
    topics=(
        TopicPolicy(
            label="mitigation_status",
            description="Current active traffic shift, feature flag kill-switch, or rollback state.",
            supersession_mode="SINGLETON",
            ttl_days=14,
        ),
        TopicPolicy(
            label="incident_roles",
            description="Active Incident Commander and Communications Lead.",
            supersession_mode="CANONICAL_SLOT",
            allowed_slots=("role:incident_commander", "role:comms_lead"),
            ttl_days=None,
        ),
    ),
    authority_boundaries=(
        AuthorityBoundary(
            protected_domain="sla_credit_commitments",
            system_of_record="Legal / Enterprise Contracts",
            protected_attributes=("credit_percentage", "payout_amount"),
        ),
    ),
)
```

Passing `INCIDENT_PACK` into `MongoDomainContextEngine` automatically provisions the matching scoped compound B-Tree index, Atlas `$vectorSearch` filter fields, and LLM structured-output JSON Schema.

---

## Inspecting Live State in `mongosh`

After running with `--mongo-uri`, you can inspect active, bi-temporally superseded (`invalid_at != null`), and quarantined (`is_quarantined: true`) documents directly:

```bash
mongosh --quiet --eval 'db.getSiblingDB("agent_context_demo").domain_context_b2b_accounts.find({}, {embedding: 0}).pretty()'
```
