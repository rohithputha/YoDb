# AQL — Phase 2 workshop talk: speaking script (12 minutes, three presenters)

Rohith: slides 1–4 (3:00) · Ananth: slides 5–8 (4:00) · Charan: slides 9–13 (4:45) · total ≈ 11:45, leaving slack for the handovers.

Rules we stick to: read the script, don't improvise additions; the person speaking advances the slides; handovers are one sentence, no "thank you"; if the timekeeper shows 10:00 and Charan is not yet on slide 11, he skips the E3 sentence on slide 11 and the finding-by-finding read on slide 12 and goes straight to the conclusion.

Word counts are at about 140 words per minute. The time in brackets is the clock when that slide should *start*.

---

## ROHITH — slides 1–4 (0:00 → 3:00)

### Slide 1 · Title [0:00, 30 s]

Good afternoon. We are Group 9, and our project is AQL, a typed abstract query layer for heterogeneous retrieval in AI agent workflows.

The idea in one sentence: instead of letting an LLM agent write raw SQL, vector or graph queries, we give it one typed plan language that we check against the schema before anything runs. A wrong plan is refused with a reason, and every answer comes back with the record IDs it rests on.

Three numbers to keep in mind: on 206 held-out questions, answer F1 0.925 against 0.852 for a tool agent and 0.808 for a router; zero invalid queries reach the database, where the tool agent has a quarter of its statements rejected; and we do it on a third of the prompt tokens.

### Slide 2 · One question, three stores [0:30, 55 s]

Here is the kind of question we target. "Find highly rated Tampa restaurants whose reviews describe a quiet, relaxed atmosphere, and whose categories are shared with places this user reviewed." One sentence, three stores: a structured filter on stars and city, which is SQL; a semantic match on review text, which is a vector index; and a relationship traversal from the user through reviews to categories, which is a graph.

How agents do this today: one tool per store, and the LLM is the glue. That has three problems. The model writes SQL or Cypher against field names it may have invented, and a wrong join key still returns rows. The graph step needs IDs from the vector step, and they travel as text the model wrote, unbounded and unchecked. And the result comes back as prose, so nobody can say which records the answer actually came from. Easy to prototype; weak guarantees.

### Slide 3 · Research problem and questions [1:25, 55 s]

So the problem is: given a question and the registered metadata of the sources, choose the sources, produce a plan that is valid before it runs, issue only read-only native queries, combine the results, and return the answer with its evidence.

We registered three hypotheses in Phase 1. RQ1, accuracy: does a typed, schema-grounded plan give more executable queries and better answers than tool calling and routing? H1 says at least 20 percent fewer invalid native queries, at a cost of at most two F1 points. RQ2, scheduling: does reading independent sources concurrently cut latency? H2 says 25 percent lower P95. RQ3, schema context: which representation of the schema plans best, and what does it cost in tokens? H3 says a retrieved typed fragment is smaller than the full schema and more valid than descriptions alone. Experiments E1, E2 and E3 test them.

### Slide 4 · Four technical challenges [2:20, 40 s]

Four challenges drive the design, and I will say two aloud. Planning across dependencies: a graph step may need the IDs of a vector step, while two filters could run at once, and picking tools fixes neither the order nor the size of the transfer. And native query reliability: generated SQL or Cypher can run and still be wrong, and retrying on execution errors cannot catch a bad join key or a type mismatch before the work is issued. Each challenge maps to one of our ideas, and Ananth will show you the system.

> **Handover:** Rohith advances to slide 5 and says: "Ananth."

---

## ANANTH — slides 5–8 (3:00 → 7:00)

### Slide 5 · System overview [3:00, 1 min 20 s]

This is the whole system, and the thing to notice is the line between the two rows.

In the top row nothing touches the database. The catalog is a typed description of the datasets, fields, relationships and rules. The schema index scores every catalog entry for the question, lexically and by embedding, and keeps the top twelve. The model writes a JSON plan of one or two typed queries, or a coded refusal. And the static validator binds every name in that plan to the catalog and checks types, relationship direction and limits.

If something is wrong, the model does not get an exception; it gets a coded error with a location, like "field not found at where, all, one", and it can repair the plan, up to twice. That gold arrow is the loop the whole result rests on.

Only a validated plan crosses into the bottom row. A cost-based planner decides what to push down and in what order, from Postgres statistics. The compilers emit parameterized SQL, a pgvector ranking, or Cypher inside AGE's cypher function. The executor runs it read-only with batched, typed ID transfer, and returns the answer together with the record IDs of every step.

Maroon boxes are ours; the gray ones are existing systems: PostgreSQL 16 with pgvector and Apache AGE, BGE embeddings, and Qwen3-235B on ASU's endpoint. One scope note: vector and graph are separate engines with their own operators, but they live in one PostgreSQL.

### Slide 6 · The typed IR [4:20, 1 min 10 s]

This is the central idea, so let me walk through one plan. It finds the highly rated businesses that user u7 reviewed. The plan names a dataset, user; a filter on its id; a traversal over the relationship user-reviewed-business, selecting name and stars and applying the rule highly-rated; an ordering; and a page. Never a table, never a column, never SQL.

Before anything runs, the validator checks five things: every dataset, field, rule and relationship exists; operator and value types match the field; the relationship applies to this dataset in this direction; extension terms like similarity are placed legally; and the limits, one traversal, bounded rows, reads only.

A mistake comes back as the red line: field not found, at this location, unknown field "rating" on dataset business. That exact text is what the model sees to repair.

Only then do we compile, per source capability: a filter becomes parameterized SQL with the predicates pushed down; a similarity term becomes an order-by on embedding distance in pgvector; a graph edge becomes a fixed Cypher match whose only parameter is the list of IDs. We check the output of the model instead of constraining its decoding, and Charan will show you why that matters.

### Slide 7 · Typed ID transfer and provenance [5:30, 40 s]

Idea two is how IDs move and how results merge. A second step receives the first step's IDs through a typed reference, capped at a thousand per batch. Graph edges are read with one fixed Cypher query, the ID list in batches. And rows from different engines merge on declared keys, never by matching text; a vector distance stays a ranking column, not a score mixed into something else.

A tool agent passes IDs as text it wrote itself, so nothing stops a malformed or unbounded list. Here every transfer is typed and capped. The bottom row is the real physical plan our engine prints for the query on the previous slide: a SQL scan, an AGE edge scan in batches, a SQL scan for the IDs reached, and the join at the coordinator. Whether both sides of a join are read at once is a cost decision, and E2 tests it.

### Slide 8 · Implementation and setup [6:10, 50 s]

What we built: the engine, with the catalog, the IR, the cost-based planner, the three compilers and the executor; the Yelp data layer; the planner with three schema representations and the repair loop; a 240-question benchmark with executable oracles; and the baselines. About 18,000 lines of Python, 751 unit tests, and 30 end-to-end cases against real AGE and pgvector.

The setup: a deterministic Yelp sample, 10,000 businesses, 100,000 reviews with BGE embeddings, 50,000 users, 200,000 friendship edges. 34 templates give 240 questions in four classes: single-source, independent multi-source, dependent chains, and stress questions that must be refused. 206 are held out. The gold plans reproduce every oracle answer, which validates the engine itself.

Four systems share the same model, Qwen3-235B at temperature zero, the same limits and the same database: our planner, B1 the tool agent writing raw SQL, vector and Cypher calls, B2 our re-implementation of the router design, and B3 the oracle plan. Everything ran on an ASU Sol node. Two changes from Phase 1: pgvector and AGE in one PostgreSQL instead of Qdrant and Neo4j, which was our planned fallback, and a larger shared model. Charan has the results.

> **Handover:** Ananth advances to slide 9 and says: "Charan."

---

## CHARAN — slides 9–13 (7:00 → 11:45)

### Slide 9 · E1, RQ1 [7:00, 1 min 25 s]

E1 answers RQ1. On the 206 held-out questions the planner reaches answer F1 0.925, against 0.852 for the tool agent and 0.808 for the router; the oracle plan is 1.0 in every class.

Let me be careful with the invalid-query number. Our zero is by construction: the validator blocks them. The fair comparison is how often a first attempt fails, and that is about one in four for us, roughly as often as the tool agent's statements get rejected. The difference is where the failure is caught. Ours are caught before execution, with a coded location, so the model repairs them; the tool agent's reach the database, 92 of its 356 statements were rejected, and after a few rejections it gives up.

So accuracy went up, not down. The largest gain is on dependent chains, 18 points, where IDs pass as typed references instead of text. Provenance F1 is 0.914 against 0.82 and 0.78, and we use a third of the tokens: 4,000 per question against 12,700. The confidence intervals overlap at the edge, so we call the gap over B1 directional.

And where we lose: the independent class. There the model wanted two traversals in one query, which our IR does not support yet. The tool agent, writing SQL, just joins three tables.

### Slide 10 · E2, RQ2 [8:25, 55 s]

E2 answers RQ2 with the same gold plans run two ways: concurrent reads where the planner allows them, and forced sequential. The answers were identical.

Our first rule read both sides of a join at once whenever they fit, and that was 10 to 100 times slower: on one template, 1,773 milliseconds against 11 for probing by keys. Reading a side whole moves thousands of rows and makes Postgres scan the table, where a key probe uses the index. We replaced it with a cost rule, read the other side whole only if it is at most four times the driver and under 5,000 rows, and now the two tie on 16 of 17 join templates; one template explains the whole P95 gap you see.

So H2 is not met on one local database, and we understand why: a round trip costs under a millisecond, so there is almost nothing to overlap. Scheduling has to be driven by cost, not by independence alone, and a fair test needs separate, remote stores, which is Phase 3.

### Slide 11 · Ablations and E3 [9:20, 1 min 10 s]

Two more experiments explain where the RQ1 result comes from.

The ablations first. Without the repair loop, F1 falls from 0.925 to 0.748, and on independent questions to 0.33. A quarter of first attempts fail validation, mostly a relationship that does not apply or a feature the IR lacks, and the coded error brings the second attempt home: plus 17.7 points overall, plus 51 on that class.

Constraining decoding with the output's JSON schema, which is what structured-output APIs offer instead, is far worse: F1 collapses to 0.29, because the model emits minimal plans with no traversal and wrong value types. So we check after generation and feed the error back; the two are not interchangeable.

Then RQ3, briefly. The three schema representations plan equally validly, 0.94 to 0.95. The retrieved typed fragment is 5 percent smaller than the full catalog but scores lowest on chains, where top-12 retrieval sometimes leaves out the relationship the second step needs. H3 holds for size, not for validity: with a strong model and the repair loop, the representation decides what the model attempts, not whether it validates.

### Slide 12 · Findings and remaining work [10:30, 45 s]

Four findings, each as what we measured and what it teaches us. One: the errors do not go away; a typed plan moves them before execution, where they can be repaired, and that is where the accuracy comes from. Two: the mechanism is the coded error fed back to the model, more than the schema shown to it. Three: the biggest gains are on graph, chain and similarity questions, and most remaining misses need two traversals, so widening the IR is our first item. Four: scheduling must be cost-aware and only pays on round-trip-bound sources, so retesting H2 on separate stores is the second.

Before Phase 3 we also add a paired significance test and a smaller model with paraphrased questions, run the LlamaIndex version of B2, and write the report. Everything reruns with one command, so every new run regenerates the same tables.

### Slide 13 · Conclusion [11:15, 30 s]

To conclude. The problem: agents glue relational, vector and graph tools together with weak guarantees. The idea: a typed plan over a schema index, validated before it runs, compiled to native queries, returned with evidence. The result: F1 0.925 against 0.852 and 0.808, no invalid query reaching the database, a third of the tokens. The insight: the gain comes from validating and feeding errors back, not from constraining the model.

Thank you. We are happy to take questions.

> Advance to slide 14 (references and contributions) and leave it up during Q&A.

---

## Q&A — who answers what

Whoever is asked answers; if it's your area, take it; otherwise hand to the owner with "Ananth has that". Keep answers to three sentences.

**"Isn't zero invalid queries trivial if a validator blocks them?"** — Charan. Yes, the zero is by construction; the claim is that the first-attempt failure rate is about the same as the tool agent's, and ours get repaired, so F1 went up by 7 points instead of down. The no-repairs ablation shows the errors were real: without the loop, F1 is 0.75.

**"Is one PostgreSQL really heterogeneous?"** — Ananth. Vector and graph are separate engines with separate operators and query languages, compiled separately; cross-store identity uses declared keys. Separate hosts are Phase 3, and E2 is exactly the evidence that the topology matters.

**"Why not just let the agent write SQL?"** — Charan. Raw SQL wins where our IR is too narrow; the tool agent is 0.98 on independent questions, and we show those templates. Our gain is on chains, graph and similarity questions, plus pre-execution checks and provenance. Widening the IR is the first Phase 3 item.

**"Why did the grammar fail?"** — Ananth. With the JSON-schema grammar on this vLLM the model emitted structurally minimal plans, no traversal, wrong value types. We cannot yet separate the model from vLLM's grammar backend; trying a second backend is future work.

**"Why did the retrieved schema lose?"** — Rohith. Our catalog is about 865 schema tokens, so there is little to prune, and top-12 retrieval sometimes drops the relationship a chain needs. It should pay off on large catalogs, which we have not tested.

**"Isn't this just self-debugging?"** — Rohith. Self-debug repairs after the database reports an error. Our errors come from a typed check before anything runs, so we also catch mistakes that execute silently, like a wrong relationship direction or an unbounded ID list.

**"End-to-end latency?"** — Charan. Not reported: the shared endpoint queued our 32 parallel requests. Planning is 1.29 model calls per question; retrieval is tens of milliseconds.

**"What did each of you do?"** — each answers for themselves, one sentence, from the contributions box on slide 14.
