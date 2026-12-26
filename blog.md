# Your AI Agent Doesn't Have a Memory Problem. It Has a Domain Problem.

Picture this. It is Day 75 of a major enterprise rollout.

Priya, a Customer Success Manager, just inherited the Acme Corp account. She has a Quarterly Business Review in twenty minutes, so she asks her company’s AI assistant for a quick brief:

> *"Who is our executive sponsor at Acme, and are there any procurement or technical blockers I should know about?"*

The agent searches its memory store and replies with confidence:

> *"Your executive sponsor is Marcus Vance (VP of Infra). Watch out—users are frustrated with dashboard load times. Also, Acme's ARR is $420k across 900 seats."*

Every single sentence in that brief is wrong.

Marcus left the company a month ago; Dana Lin replaced him as Head of Cloud Infrastructure. The dashboard latency was a two-day hiccup during the early pilot sixty days ago—it’s been fixed for two months. And Acme’s actual ARR in Salesforce is $180k; the $420k figure was an unverified guess an Account Executive tossed into Slack.

Priya walks into the QBR completely blindsided.

If you have built an AI agent with memory in the last two years, you have probably seen a version of this happen. And if you tried to fix it, you probably walked down the exact same three-step staircase every engineering team walks down.

Let’s walk down it together—because by the third step, the real architecture becomes obvious.

---

## Step 1: The 1:1 User Memory Trap

Most agent memory frameworks start with a **Personal Assistant** mental model. You pass a `user_id`, the framework extracts facts from the chat, and it recalls them later.

That works great when an agent is remembering *my* favorite airline or *my* Python formatting preferences. It falls apart the second you put an agent inside a team.

In Priya’s QBR scenario, an Account Executive (Jordan) ran discovery on Day 1. A Solutions Engineer (Taylor) ran the security review on Day 5. Priya didn't join the account until Day 75. If your memory layer is scoped to `user_id`, Priya starts completely cold.

**Lesson 1:** In B2B and engineering workflows, context doesn't belong to a user. It belongs to a **shared domain entity**—a customer account, a microservice repository, an incident ticket, or a clinical case.

---

## Step 2: The Shared Vector Store Hangover

"Easy fix," you think. "We’ll scope the vector store to `account_id` instead of `user_id` so the whole team shares one memory pool!"

Now Priya sees everything Jordan and Taylor logged. Problem solved—until Day 45, when Taylor mentions in a call:

> *"Org update at Acme: Dana Lin took over as Head of Cloud Infrastructure, replacing Marcus Vance."*

Because Jordan originally logged *"VP of Infra"* and Taylor logged *"Head of Cloud Infrastructure"*, a schema-less vector store often treats them as two separate facts. Both stay in the index. Both get retrieved. Now the agent is hallucinating between two VPs.

Worse, vector stores have no sense of **ephemeral vs. permanent truth**. That Day 10 complaint about dashboard load times sits right next to Acme’s permanent SOC2 Type II compliance requirement, carrying the exact same weight forever. And Jordan’s casual Slack guess about "$420k ARR" gets embedded right alongside verified facts, silently poisoning your agent’s grasp of reality.

**Lesson 2:** Shared memory without lifecycle rules isn't a knowledge base. It's a junk drawer.

---

## Step 3: The Temporal Graph Detour

At this point, sophisticated teams reach for a **Bi-Temporal Knowledge Graph**.

This is a genuine leap forward. By tracking `valid_at` and `invalid_at` timestamps on edges, a temporal graph can retire the Marcus Vance edge the moment Dana Lin takes over—preserving history while keeping current retrieval clean.

But pause and look at what you just signed up for:
1. You are now operating and syncing a separate graph database alongside your primary operational database.
2. You *still* don't have **per-topic decay** (a temporary 30-day workaround and a permanent org chart live under the same retention rules unless you build custom cron jobs).
3. You *still* don't have **System-of-Record guardrails** stopping chat rumors from masquerading as CRM or Git truth.

Which brings us to the conclusion you’ve probably already arrived at.

---

## The Missing Primitive: A Declarative Domain Context Layer

What Priya’s agent actually needed wasn't a smarter prompt or a bigger vector database. It needed a **Domain Context Pack**—a declarative schema that tells the memory engine four things:

1. **Hierarchical Entity Scopes:** Strict isolation keys (`tenant_id` + `account_id`, or `org_id` + `repo_id`) so context is shared across teammates but never leaks across customers.
2. **Canonical Slot Taxonomies:** Instead of letting an LLM invent free-form keys on every turn, you constrain structured extraction to an explicit enum (e.g., `role:vp_infrastructure`). Whether a rep says *"VP of Infra"* or *"Head of Cloud Infrastructure"*, both coerce to the exact same slot—guaranteeing clean bi-temporal supersession.
3. **Per-Topic TTL Decay:** Soft sentiment expires in 60 days. Temporary incident workarounds expire in 30 days. Architecture decisions and stakeholder maps never expire.
4. **System-of-Record Authority Boundaries:** Chat is allowed to record context, *never* to overwrite canonical ledgers. If someone estimates ARR in Slack or suggests bypassing CI checks, the write is **quarantined** (logged for audit, excluded from agent prompts), and the agent is instructed to query the live System of Record instead.

### Prove It’s Horizontal: Same Primitive, Two Completely Different Worlds

If this is a real architectural primitive, it shouldn't require custom `if/else` code for every use case. You should be able to declare two completely different verticals using the exact same dataclass:

```python
# Vertical A: B2B Customer Account Context
B2B_ACCOUNT_PACK = DomainContextPack(
    pack_id="b2b_account_context_v1",
    required_scope_keys=("tenant_id", "account_id"),
    topics=(
        TopicPolicy(
            label="stakeholder_map",
            supersession_mode="CANONICAL_SLOT",
            allowed_slots=("role:vp_infrastructure", "role:ciso", "role:economic_buyer"),
            ttl_days=None,  # Permanent until superseded
        ),
        TopicPolicy(
            label="account_sentiment",
            supersession_mode="SINGLETON",
            ttl_days=60,    # Soft pilot friction auto-decays in 60 days
        ),
    ),
    authority_boundaries=(
        AuthorityBoundary(
            protected_domain="contract_commercials",
            system_of_record="CRM / Billing Ledger",
            protected_attributes=("annual_recurring_revenue", "licensed_seats"),
        ),
    ),
)

# Vertical B: Software Repository Context (Coding & SRE Agents)
SOFTWARE_REPO_PACK = DomainContextPack(
    pack_id="software_repo_context_v1",
    required_scope_keys=("org_id", "repo_id"),
    topics=(
        TopicPolicy(
            label="architecture_decision",
            supersession_mode="CANONICAL_SLOT",
            allowed_slots=("subsystem:rpc_auth", "subsystem:db_routing"),
            ttl_days=None,  # ADRs persist until a new ADR supersedes them
        ),
        TopicPolicy(
            label="operational_workaround",
            supersession_mode="CANONICAL_SLOT",
            allowed_slots=("workaround:worker_pool", "workaround:rate_limit"),
            ttl_days=30,    # Temporary thread-pool hacks expire in 30 days
        ),
    ),
    authority_boundaries=(
        AuthorityBoundary(
            protected_domain="branch_and_release_governance",
            system_of_record="Git Branch Protection / Policy-as-Code",
            protected_attributes=("required_ci_checks", "direct_push_to_main"),
        ),
    ),
)
