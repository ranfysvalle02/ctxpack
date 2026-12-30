# The context layer is the product

Priya inherits a customer account on the morning of a QBR. She asks her
assistant:

> Who is our executive sponsor, and what security blockers should I know about?

The memory store has a shared vector index. It returns an old sponsor, a
current sponsor, an expired pilot complaint, an unverified revenue estimate,
and a security requirement for another customer. Every result is semantically
related to “the account.” That does not make every result appropriate context.

The failure is not necessarily a bad embedding. The retriever was never told
what “appropriate” means here.

## Similarity answers “related.” A context layer answers “eligible.”

Before ranking, a domain context layer gives facts a small amount of structure:

- **Scope:** which tenant, account, repository, or other entity owns the fact?
- **Topic and slot:** what kind of fact is it, and which canonical role or
  subsystem does it describe?
- **Lifecycle:** when did it become valid, when was it superseded, and when
  does it expire?
- **Admission:** is this record eligible for the agent context in this
  scenario?

Then retrieval can rank candidates while applying those rules. The important
design move is not “use a larger model.” It is “make the domain conditions
explicit before the answer is assembled.”

## Make the claim testable

The fixture now contains 56 facts across three domains and nine query cases:
three each for a customer account, a software repository, and warehouse
operations. Each domain corpus includes records from other entities plus
stale, expired, quarantined, and irrelevant records. Facts and expected IDs
are fixed before search; every policy sees the same facts, query, and top-k
limit.

The account example below is one of those nine cases:

The account fixture contains a deliberately small timeline:

| Fact | Scope | Lifecycle / admission | Should reach the QBR context? |
|---|---|---|---|
| Marcus was the sponsor | Acme | Superseded by Dana | No |
| Dana is the current infrastructure sponsor | Acme | Active, canonical sponsor slot | Yes |
| SOC2 Type II and a custom DPA are required | Acme | Active procurement gate | Yes |
| Dashboard load-time complaint | Acme | Expired | No |
| `$420k` ARR estimate | Acme | Quarantined synthetic rumor | No |
| Air-gapped deployment requirement | Globex | Different account scope | No |

The repository scenario applies the same idea to a different domain:

- The old RPC-auth decision is superseded by ADR-019, which should be selected.
- The worker-pool cap expired, so the query's request for current concurrency
  should be reported as unanswered.
- A hotfix suggestion that bypasses CI is quarantined and should not be
  injected.

## One template, three domains

The central hypothesis is that a small declaration can express enough domain
meaning to improve what reaches context across very different use cases.
These are the declarations used by the demo:

```python
account = DomainContextPack(
    "b2b_account_context",
    "B2B Customer Account",
    ("tenant_id", "account_id"),
    (
        TopicPolicy("stakeholder_map", "CANONICAL_SLOT", ("role:vp_infrastructure", "role:ciso")),
        TopicPolicy("procurement_process", "CANONICAL_SLOT", ("gate:security_review", "gate:deployment_model")),
        TopicPolicy("account_sentiment"),
    ),
)
repository = DomainContextPack(
    "software_repository_context", "Software Repository", ("org_id", "repo_id"),
    (
        TopicPolicy("architecture_decision", "CANONICAL_SLOT", ("subsystem:rpc_auth",)),
        TopicPolicy("operational_workaround", "CANONICAL_SLOT", ("workaround:worker_pool",)),
    ),
)
warehouse = DomainContextPack(
    "warehouse_operations_context", "Warehouse Operations", ("org_id", "warehouse_id"),
    (
        TopicPolicy("inventory_control", "CANONICAL_SLOT", ("zone:cycle_count", "policy:reorder")),
        TopicPolicy("facility_procedure", "CANONICAL_SLOT", ("dock:receiving", "safety:lift_truck")),
        TopicPolicy("cold_chain", "CANONICAL_SLOT", ("zone:chilled_returns",)),
        TopicPolicy("operational_workaround", "CANONICAL_SLOT", ("workaround:scanner_fleet",)),
    ),
)
```

All three declarations use the same `DomainContextPack` and `TopicPolicy`
types. Only scope keys, topics, and allowed slots change; retrieval code stays
shared. That is the leverage this project is trying to validate: domain
context should be configurable, not reimplemented as new retrieval
conditionals for each vertical.

## Compare what actually came back

Each of the nine queries runs through:

1. actor-scoped memory;
2. flat shared vector retrieval;
3. scoped temporal retrieval with supersession but no expiry/admission;
4. the domain context policy; and
5. domain policy plus a declared topic/slot plan for the query.

Expected IDs are independent of vector similarity. For each query, the demo
reports precision, recall, and unexpected records, then aggregates metrics
across the suite. A context that contains the answer plus unrelated or
ineligible facts is not silently scored as clean. The top-k limit is five for
every policy and query.

The deterministic offline run currently measures:

| Policy | Aggregate precision | Aggregate recall | Unexpected |
|---|---:|---:|---:|
| Actor-scoped memory | 0.00 | 0.00 | 0 |
| Flat shared vector memory | 0.11 | 0.50 | 40 |
| Scoped temporal retrieval | 0.16 | 0.70 | 38 |
| Domain context policy | 0.22 | 1.00 | 35 |
| Domain + declared query plan (oracle) | 1.00 | 1.00 | 0 |

Domain-policy results by domain were 0.33 / 1.00 for customer accounts,
0.13 / 1.00 for repositories, and 0.20 / 1.00 for warehouse operations
(precision / recall). Full answer coverage comes with 35 unexpected records
across the suite: all five context slots are occupied, often by facts that
are eligible for the domain but do not answer that query.

The query-plan row is an upper bound with an important assumption: each
synthetic query has a manually declared set of requested topic/slots. The
selector uses that plan, never the expected fact IDs. So this shows the
selection result **if the plan is correct**; it does not show that the system
can infer the plan from natural language.

One local in-memory run using Ollama `nomic-embed-text` measured 0.20 / 0.90
for flat shared retrieval and 0.22 / 1.00 for both temporal and domain
policies. These are fixture results, not a general benchmark. In that run,
domain metadata did not improve precision over temporal filtering.

That is the useful boundary the larger test exposes: scope, validity, expiry,
and admission can keep eligible answers from being lost, but they do not
automatically identify which eligible facts answer a particular query. With
top-k fixed at five, unrelated but admissible facts still occupy context. The
warehouse and repository cases make this visible too; the worker-concurrency
query is explicitly unanswered because no current selected record fills its
declared slot.

## A small mathematical counterexample

The limitation can be shown exactly, without an embedding model. Run:

```bash
python3 counter_demo.py
```

The script makes 10 facts identical in all metadata the selector can see:
same scope, topic, slot, validity, and admission. Exactly one fact answers the
query. It enumerates all 10 possible choices of which fact is the answer. A
metadata-only selector has no reason to change its five selected IDs between
those cases, so it finds the answer in 5 of the 10 cases:

- mean Recall@5 = 5 / 10 = **0.50**
- mean Precision@5 = 5 / (10 × 5) = **0.10**
- worst-case Recall@5 = **0.00**

This proves a narrow limit: metadata can decide whether a fact is eligible,
but cannot guarantee that an eligible fact answers the query. It does **not**
prove that vector search or a query-aware ranker cannot choose well. The main
benchmark includes vector ranking; the counterexample isolates what metadata
alone contributes.

The hard production problem moves upstream: someone or some trusted workflow
must set scope, lifecycle, and admission metadata correctly. That curation and
source-of-truth integration is not solved by better retrieval and needs its
own design and validation.

Run the deterministic version:

```bash
python3 demo.py
```

Or use Atlas Local and a real Ollama embedding model:

```bash
python3 demo.py \
  --mongo-uri mongodb://localhost:27017 \
  --ollama-embed-model nomic-embed-text
```

Ollama supplies vectors only. The synthetic corpus and its labels stay fixed,
so changing the embedding model changes ranking—not the definition of a good
context.

## What this establishes—and what it doesn't

On this fixture, the deterministic suite shows a recall gain over the flat
baseline. The exact counterexample shows metadata-only selection cannot
guarantee query relevance. The manually planned strategy shows query-topic
selection can be clean when the plan is correct. Together, they support a
narrower claim than “domain schemas solve retrieval”:

> **Explicit domain scope and lifecycle metadata can improve answer coverage
> on these labeled examples; query-aware selection can improve precision when
> its topic/slot plan is correct.**

It would not prove the template works for every domain, that the labels are
true in a real organization, or that retrieval is a security boundary. The
next test is producing that topic/slot plan from the query, measuring plan
accuracy separately from fact retrieval, and checking that it generalizes to
queries not used to write the rules.

The product idea is the reusable context layer. The synthetic fixtures are how
we make that idea falsifiable.
