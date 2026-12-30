# One context layer. Different domains.

**The idea:** agent memory should do more than rank similar text. It should
select context according to what a fact means in its domain: where it belongs,
which canonical slot it fills, whether it is still current, and whether it is
eligible to reach the agent.

This project tests that idea with a fixed, labeled synthetic corpus. The same
small schema-and-lifecycle template is configured for a customer account and a
software repository. The demo compares what four retrieval policies actually
put in context and measures precision, recall, and unexpected facts.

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

The same corpus, query, and top-k limit go through four context-selection
policies:

| Policy | What it knows |
|---|---|
| Actor-scoped memory | Only facts attributed to the requesting actor. |
| Flat shared vector memory | Similarity ranking, without domain or lifecycle rules. |
| Scoped temporal retrieval | Entity scope and supersession, but not expiry or admission. |
| Domain context layer | Scope, canonical topic/slot, current validity, expiry, and fixture admission. |

Each scenario declares expected fact IDs before retrieval. Precision is the
share of selected records that are expected; recall is the share of expected
records selected. If a query asks for something with no current eligible
record, the demo reports that part as unanswered instead of filling the gap
with stale context.

The fixtures are synthetic and their labels are supplied by the scenario.
This tests whether retrieval respects known context rules; it does not certify
that a fixture reflects truth in a real organization or that a database filter
is production authorization.

## Tests

One focused module checks the selection behavior against the synthetic labels:
scope isolation, supersession, expiry, admission, and ID-based metrics.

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
`TopicPolicy` structure with `org_id`/`repo_id`, architecture slots, and a
temporary-workaround topic. The supported topic modes are unfiltered (`NONE`)
and slot allowlisting (`CANONICAL_SLOT`); fact lifecycle is handled by
validity and expiry metadata. The domain changes; selection mechanics stay the
same.

## Project files

- [`demo.py`](./demo.py): the single, primary context-selection demo.
- [`blog.md`](./blog.md): the story, thesis, and careful limits of the claim.
