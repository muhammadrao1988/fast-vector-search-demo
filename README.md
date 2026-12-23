# Fast vector search: find the closest matches without checking everything

A small demo that goes with my LinkedIn post on fast vector search.
The slides and the post text are in [`post/`](post/).

## The idea

An **embedding** is a list of numbers that holds the meaning of a text. Texts
with a similar meaning get similar numbers. To answer a question, you look for
the stored texts whose numbers are closest to the question's numbers.

Comparing the question with every stored text is exact but slow. An **HNSW
index** is a map that links each item to its close neighbours, so a search
visits only a small part. That is much faster, but the result is "almost
exact". The share of the true best results it finds is called **recall**.

**Want to understand every step?** Read [HOW-IT-WORKS.md](HOW-IT-WORKS.md): it follows one question from text to answer.

## What the demo does

It uses Postgres with the pgvector extension, as in the post.

**Part A: search by meaning.** 30 short shop texts with real embeddings.

```
Q: How do I get my money back?
   0.580  Refunds are paid to the original payment method within five working days.
   0.631  You can send unused items back within 30 days after delivery.
   0.632  Use the return label from your account page and the return is free.
```

The question and the best match share no words. The number is the distance:
smaller means closer in meaning.

**Part B: speed against recall.** 100,000 vectors, top 10, the same searches
with no index and with an HNSW index at three settings.

Result of a real run (18 December 2026, Apple M5 Pro laptop, average of 20 searches):

```
search                how           milliseconds   recall
no index              full scan            12.36    100%
HNSW, ef_search=40    index scan            2.42     65%
HNSW, ef_search=100   index scan            3.41     86%
HNSW, ef_search=200   index scan            4.37     94%

The index took 30 seconds to build and uses 130 MB.
```

- With the default setting the index is 5 times faster, but it finds only 65% of the true top 10.
- A higher `ef_search` finds more of them and costs a little more time.
- So you tune one setting and **measure recall on your own data**.

The three commands from the post are all in `demo.py`:

```sql
CREATE INDEX ON items USING hnsw (embedding vector_cosine_ops);
SELECT id FROM items ORDER BY embedding <=> $1 LIMIT 10;
SET hnsw.ef_search = 100;   -- default 40
```

## What it does not show

- **The data in part B is made up.** Real embeddings form groups, so the test
  vectors are built as 20 groups with noise. I chose these numbers so the
  trade-off is easy to see. It is not a benchmark.
- **Recall depends heavily on the data.** With 1,000 tidy groups the same index
  found 100% at every setting. With purely random vectors it found only 10% to
  26%. Your own data will give its own numbers.
- **100,000 is small.** A full scan still takes only 12 milliseconds here. The
  gap grows with the size: at 100 million a full scan is far too slow.
- **Memory and build time grow too.** 130 MB and 30 seconds here; at 100
  million vectors the index is far larger and takes hours.

## Run it yourself

**The easy way, one command:**

```
./run.sh
```

It starts what is needed, runs the demo and cleans up. The steps below do the same by hand.

You need Docker. You need no key and no Python packages.

```
docker compose up -d --build --wait
python3 demo.py
docker compose down -v
```

The embeddings for part A are saved in `embeddings.json`. To make them again
(only needed if you change `texts.json`), put an Amazon Bedrock API key in a
file **outside** this project, `~/.config/ai-demos/bedrock.env`, and run
`python3 embed.py`. That makes one small call per text (33 calls).

## Learn it: 4 small experiments

1. **Run it as it is** and read the table.
2. **Change `NOISE`** at the top of `demo.py` from `1.5` to `0.5` and run again.
   The groups are now tidy, and recall goes up.
3. **Change `ROWS`** to `300_000`. The full scan gets slower. The index search
   stays almost the same, but the build takes longer.
4. **Add your own text** to `texts.json`, run `python3 embed.py`, and ask a
   question about it.

## Read the code in this order

| In `demo.py` | What to look at |
|---|---|
| The settings at the top | Size of the test, number of groups, noise |
| `part_a()` | A table with a vector column, and a search by distance |
| `search()` | The search query, and how the time is read from `EXPLAIN` |
| `part_b()` | Exact search first, then the index, then recall |

## Sources

- [pgvector](https://github.com/pgvector/pgvector)
- The embeddings were made with Amazon Titan Text Embeddings V2 on Amazon Bedrock.
