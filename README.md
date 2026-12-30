# One context layer. Different domains.

**The idea:** agent memory should do more than rank similar text. It should
select context according to what a fact means in its domain: where it belongs,
which canonical slot it fills, whether it is still current, and whether it is
eligible to reach the agent.

This project tests that idea with 56 fixed, labeled synthetic facts across
three domains: customer accounts, software repositories, and warehouse
operations. It runs three queries per domain and compares five retrieval
policies, including one with a manually declared query plan.

It is a focused experiment, not proof that one template works perfectly for
every domain. Its purpose is to make the value measurable and the next domain
easy to try.

## Run the demo

The in-memory run needs only Python:

```bash
python3 demo.py
```

For Atlas Local vector search:

```bash
docker run -d --name atlas-local -p 27017:27017 mongodb/mongodb-atlas-local
pip install pymongo
python3 demo.py --mongo-uri mongodb://localhost:27017
```

Optionally use Ollama for embeddings:

```bash
ollama pull nomic-embed-text
python3 demo.py \
  --mongo-uri mongodb://localhost:27017 \
  --ollama-embed-model nomic-embed-text
```

Ollama only embeds the fixed facts and queries; it does not create, label, or
approve facts. Every Atlas run uses a unique temporary database and removes
only that database on exit.

## What the demo compares

The same corpus, query, and top-k limit go through five context-selection
policies:

| Policy | What it knows |
|---|---|
| Actor-scoped memory | Only facts attributed to the requesting actor. |
| Flat shared vector memory | Similarity ranking, without domain or lifecycle rules. |
| Scoped temporal retrieval | Entity scope and supersession, but not expiry or admission. |
| Domain context layer | Scope, canonical topic/slot, current validity, expiry, and fixture admission. |
| Domain + query plan | Domain rules plus requested topic/slots declared for the query. |

For the QBR question, the synthetic fixture declares:

```python
QueryPlan((
    ("stakeholder_map", "role:vp_infrastructure"),
    ("procurement_process", "gate:security_review"),
))
```

The query plan is a separate input, not a list of expected fact IDs. The
query-plan policy filters to those slots and then ranks the remaining facts.

Each query case declares expected fact IDs before retrieval. Precision is the
share of selected records that are expected; recall is the share of expected
records selected. The report includes per-query results, per-domain domain
policy metrics, and micro-averaged suite metrics. If a query asks for something
with no current eligible record, the demo reports that part as unanswered
instead of filling the gap with stale context.

The deterministic offline run currently measures aggregate precision/recall
of **0.11 / 0.50** for flat retrieval, **0.16 / 0.70** for temporal retrieval,
and **0.22 / 1.00** for the domain policy. A query plan raises the score to
**1.00 / 1.00**, with no unexpected records.

That last row is an **oracle upper bound**, not an automatic capability: the
synthetic query plans are manually declared topic/slot targets. The expected
fact IDs are used only for scoring, never for retrieval. This isolates what
query-aware selection could achieve when its plan is correct; producing that
plan from natural language remains untested.

One local `nomic-embed-text` run measured **0.22 / 1.00** for both scoped
temporal and domain policies. Eligibility metadata can remove inadmissible
records, but it does not necessarily improve query relevance or precision
when embeddings already retrieve the answer. Without the query plan, the
domain policy still returned 35 unexpected records across 9 queries. That
limit is part of the result, not something to hide.

The fixtures are synthetic and their labels are supplied by the scenario.
This tests whether retrieval respects known context rules; it does not certify
that a fixture reflects truth in a real organization or that a database filter
is production authorization.

## What metadata alone cannot prove

Run the exact counterexample:

```bash
python3 counter_demo.py
```

It considers 10 facts with identical eligibility metadata, one answer, and a
metadata-only selector that returns 5 facts. Across all 10 possible answer
placements, it finds the answer in 5 cases: mean recall is 0.50, mean
precision is 0.10, and worst-case recall is 0.00. This is an exact finite
counterexample, not a random simulation.

The result applies only when selection has no query-dependent signal. It does
not prove that embeddings cannot rank facts; it proves that scope, lifecycle,
and admission metadata alone cannot tell which eligible fact answers a
particular question.

## Tests

One focused module checks scope isolation, supersession, expiry, admission,
query-plan validation and label independence, aggregate metrics, the
multi-domain suite shape, and the exact counterexample.

```bash
python3 -m unittest -v test_context_selection
```

## The reusable shape

```python
DomainContextPack(
    pack_id="customer_account",
    required_scope_keys=("tenant_id", "account_id"),
    topics=(
        TopicPolicy(
            "stakeholder_map",
            "CANONICAL_SLOT",
            ("role:vp_infrastructure", "role:ciso"),
        ),
        TopicPolicy("account_sentiment"),
    ),
)
```

The repository scenario uses the same `DomainContextPack` and
`TopicPolicy` structure with `org_id`/`repo_id`; warehouse operations uses
`org_id`/`warehouse_id`, inventory and facility topics, and a scanner
workaround slot. The supported topic modes are unfiltered (`NONE`) and slot
allowlisting (`CANONICAL_SLOT`); fact lifecycle is handled by validity and
expiry metadata. The domain changes; selection mechanics stay the same.

## Project files

- [`demo.py`](./demo.py): the single, primary context-selection demo.
- [`counter_demo.py`](./counter_demo.py): an exact counterexample for metadata-only selection.
- [`blog.md`](./blog.md): the story, thesis, and careful limits of the claim.
