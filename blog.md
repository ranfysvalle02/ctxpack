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

The facts and expected IDs are written into the synthetic fixture before any
search runs. Each retrieval policy sees the same records, query, and top-k
limit. That makes the behavior we care about observable: which known records
were selected for context?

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

## One template, two domains

The central hypothesis is that a small declaration can express enough domain
meaning to improve what reaches context across very different use cases.
Here is the declaration shape used by the demo:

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
```

Both declarations use the same `DomainContextPack` and `TopicPolicy` types.
Only scope keys, topics, and allowed slots change; retrieval code stays shared.
That is the leverage this project is trying to validate: domain context
should be configurable, not reimplemented as new retrieval conditionals for
each vertical.

## Compare what actually came back

The demo runs the same query through:

1. actor-scoped memory;
2. flat shared vector retrieval;
3. scoped temporal retrieval with supersession but no expiry/admission; and
4. the domain context policy.

The expected IDs are independent of vector similarity. For each policy the
demo reports precision, recall, and unexpected records. A context that contains
the answer plus unrelated or ineligible facts is not silently scored as clean.
The top-k limit is the same across policies.

For the account fixture, the deterministic run prints:

| Policy | Precision | Recall | Unexpected |
|---|---:|---:|---:|
| Actor-scoped memory | 0.00 | 0.00 | 0 |
| Flat shared vector memory | 0.40 | 1.00 | 3 |
| Scoped temporal retrieval | 0.50 | 1.00 | 2 |
| Domain context policy | 1.00 | 1.00 | 0 |

These are synthetic fixture results, not a general benchmark. In the
repository fixture, the domain policy selects ADR-019 and explicitly leaves
current worker concurrency unanswered because no selected record fills the
declared `operational_workaround` / `workaround:worker_pool` slot.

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

## What success would mean

If the domain policy selects the expected facts with fewer unexpected records
in both scenarios, that is evidence for a narrow, useful claim:

> **Explicit domain scope and lifecycle metadata can improve context
> selection on these labeled examples.**

It would not prove the template works for every domain, that the labels are
true in a real organization, or that retrieval is a security boundary. The
next test of the “one template” idea is to add a genuinely different domain
with its own fixed corpus and expected IDs, then see whether the same
declaration and selection mechanics still express the rules without growing
domain-specific code.

The product idea is the reusable context layer. The synthetic fixtures are how
we make that idea falsifiable.
