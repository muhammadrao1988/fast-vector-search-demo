# How it works, step by step

This page follows one question through the whole demo, from text to answer.
Read it next to `demo.py` and `embed.py`.

## The life cycle in one picture

```
PREPARE (once)
  text  ──►  embedding model  ──►  256 numbers  ──►  saved in a Postgres table

ASK (every question)
  question  ──►  embedding model  ──►  256 numbers
                                           │
                                           ▼
              compare with the saved numbers, return the closest texts
```

## Step 1: a text becomes numbers (`embed.py`)

A model reads a text and gives back a list of numbers, here 256 of them. This
list is called an **embedding** or a **vector**.

```python
body = {"inputText": text, "dimensions": 256, "normalize": True}
```

- `inputText`: the text to turn into numbers.
- `dimensions`: how many numbers we want back. More numbers hold more detail
  but need more space.
- `normalize`: makes every list the same "length", so two lists can be compared fairly.

You cannot read meaning from one number. The meaning is in the whole list:
two texts with a similar meaning get lists that point in a similar direction.

Think of a city map. Every text gets an address. Texts about refunds live in
one street, texts about delivery in another. Here the map has 256 directions,
not 2.

The 33 lists are saved in `embeddings.json`, so this step runs only once.

## Step 2: the numbers are stored (`part_a()` in `demo.py`)

```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE docs (id serial PRIMARY KEY, body text, embedding vector(256));
```

- `CREATE EXTENSION vector` turns on pgvector. It adds a new column type, `vector`.
- `vector(256)` is a column that holds a list of exactly 256 numbers.

So each row is: the text, and its address on the map.

## Step 3: a question is asked

The question goes through the **same** model and becomes 256 numbers too.
This is important: question and texts must be turned into numbers by the same
model, or their addresses are on different maps.

## Step 4: find the closest texts

```sql
SELECT body FROM docs ORDER BY embedding <=> '[...the question's numbers...]' LIMIT 3;
```

- `<=>` means **cosine distance**: how different the directions of two lists are.
  0 means the same direction. A bigger number means less alike.
- `ORDER BY ... LIMIT 3`: sort all rows by distance and keep the 3 closest.

That is all a "vector search" is: sort by distance, take the top few.

In the demo, "How do I get my money back?" gets distance 0.580 to the refund
text. That is the smallest distance in the table, so it comes first.

## Step 5: why this gets slow

With no index, Postgres must compute the distance to **every** row, then sort.
This is called an exact search or a full scan.

- 30 rows: instant.
- 100,000 rows: 12 milliseconds in this demo.
- 100 million rows: seconds. Too slow for a user who is waiting.

## Step 6: the HNSW index (`part_b()`)

```sql
CREATE INDEX ON items USING hnsw (embedding vector_cosine_ops);
```

HNSW stands for Hierarchical Navigable Small World. In easy words: a map of
shortcuts between neighbours, built in layers.

Think of travelling to a house in another city:

1. **Top layer, the motorway.** Few points, long jumps. You get near the right city fast.
2. **Middle layer, the main roads.** More points, shorter jumps.
3. **Bottom layer, the small streets.** Every item is here. You walk to the closest houses.

When the index is built, every item is linked to some of its closest
neighbours. A search starts at the top, always moves to the neighbour that is
closer to the question, and goes down a layer when it cannot get closer.

So it visits a small part of the items, not all of them. That is why it is fast.

`vector_cosine_ops` tells the index to use the same distance as the query
(`<=>`). If they do not match, Postgres cannot use the index.

## Step 7: why the result is only "almost exact"

The search follows links. If the true closest item is not reachable through
the links it follows, it is missed. Nothing is wrong: this is the price of not
checking everything.

**Recall** measures this: of the true 10 closest items, how many did the index find?

The demo measures it like this:

1. Before the index exists, run the search. This is the exact answer. Save the 10 ids.
2. Build the index. Run the same search again.
3. Count how many of the 10 ids are the same. 8 of 10 is a recall of 80%.

```python
recalls.append(len(set(ids) & set(exact[query_id])) / TOP)
```

## Step 8: the setting you tune

```sql
SET hnsw.ef_search = 100;   -- default 40
```

`ef_search` is the size of the shortlist the search keeps while it walks the
map. A longer shortlist means it looks at more candidates before it stops.

| `ef_search` | Time | Recall |
|---|---|---|
| 40 (default) | 2.42 ms | 65% |
| 100 | 3.41 ms | 86% |
| 200 | 4.37 ms | 94% |

More candidates: more of the true best are found, and it takes a little longer.

There are two more settings, used when the index is **built**:

- `m` (default 16): how many links each item gets. More links: better recall, bigger index.
- `ef_construction` (default 64): how carefully the links are chosen. Higher: better index, slower build.

## Step 9: how the demo knows the index was used

```sql
EXPLAIN (ANALYZE, FORMAT JSON) SELECT ...
```

`EXPLAIN ANALYZE` runs the query and reports how Postgres did it and how long
it took. The demo reads two things from it:

- the step that read the `items` table: "Seq Scan" (every row) or "Index Scan" (the index),
- the execution time in milliseconds.

This is the same check the post recommends: do not trust that the index is
used, look at the plan.

## Step 10: why the test data is built in groups

Part B needs 100,000 vectors. Making real embeddings for that many texts would
cost money, so the demo makes numbers up.

Purely random numbers are a bad stand-in: nothing is close to anything, and the
index found only 10% to 26%. Real embeddings form groups, because many texts
are about the same topic. So the demo builds 20 random "topic centres" and
places every vector near one of them:

```
vector = centre of its topic + a little noise
```

`NOISE` decides how tidy the groups are. Small noise: tidy groups, easy for
the index. Large noise: messy groups, harder.

## What to remember

1. A text becomes a list of numbers. Close lists mean close meanings.
2. A vector search is "sort by distance, take the top few".
3. An exact search checks everything: always right, slow at scale.
4. An HNSW index follows links between neighbours: fast, almost right.
5. Recall tells you how right. You tune `ef_search` and measure it on your own data.
