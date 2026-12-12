# Part E: Retriever Evaluation

## 1. Evaluation method

The retriever was evaluated using the questions in `eval_set.json`. For each chunk configuration, the documents were chunked again and a new TF-IDF retriever was fitted.

- **Hit@1** measures the proportion of evaluation questions for which the correct source file is ranked first.
- **Hit@3** measures the proportion of evaluation questions for which the correct source file appears among the first three results.

The default configuration is **60 words per chunk with 15 words of overlap**.

## 2. Chunk-size experiment results

| Chunk size / overlap | Number of chunks | Hit@1 | Hit@3 |
|---|---:|---:|---:|
| 20 / 5 | 37 | 70.00% | 90.00% |
| 40 / 10 | 20 | 80.00% | 80.00% |
| 60 / 15 (default) | 13 | 80.00% | 100.00% |
| 150 / 30 | 6 | 80.00% | 100.00% |

### Results discussion

The **60 / 15** and **150 / 30** configurations achieved the strongest overall retrieval results: both reached 80.00% Hit@1 and 100.00% Hit@3. The 60 / 15 configuration produced 13 chunks, while 150 / 30 produced only 6 chunks.

The smallest configuration, 20 / 5, produced the most chunks (37) and achieved 70.00% Hit@1 and 90.00% Hit@3. The 40 / 10 configuration achieved 80.00% Hit@1 but only 80.00% Hit@3.

For this evaluation set, **60 / 15 is a sensible default**: it achieves the same measured hit rates as 150 / 30 while retaining more, smaller retrieval units. The experiment is based on a small evaluation set, so these results should not be treated as proof that this configuration will perform best on every dataset.

## 3. Questions missed at Hit@1 with the default 60 / 15 configuration

There were two questions for which the correct source was not ranked first.

### Miss 1: Domestic-flight identification

- **Question:** What ID do I need for a domestic flight?
- **Expected source:** `checkin.md`
- **Top-ranked source:** `refunds.md`
- **Top similarity score:** 0.2087048621

**Explanation:** TF-IDF ranks documents using the overlap and weighting of terms, not by understanding the intent of the question. The wording in the question may not match the wording used in `checkin.md` closely enough, while terms shared with the retrieved `refunds.md` chunk may have given that chunk a higher score. The exact term-level cause should be confirmed by comparing this question with the contents of both files.

### Miss 2: Dog travelling in the cabin

- **Question:** Can my dog sit with me in the cabin?
- **Expected source:** `pets.md`
- **Top-ranked source:** `baggage.md`
- **Top similarity score:** 0.2174091941

**Explanation:** The question expresses a pet-travel requirement in everyday language. If `pets.md` describes the policy using different terms, such as formal pet or animal-travel wording, TF-IDF may not recognise that those terms have the same meaning as the question. The `baggage.md` chunk received the higher lexical similarity score, even though it was not the expected source. Comparing the exact text of these two chunks would identify the overlapping terms responsible.

## 4. Proposed improvement and its cost

**Proposed change: replace or supplement TF-IDF with semantic retrieval using sentence embeddings.**

Sentence embeddings represent the meaning of a question and a document chunk as vectors. Similar meanings can therefore be matched even when they use different words. For example, a question about a dog sitting in the cabin may be matched with a pet policy that uses more formal wording. Likewise, a question about identification requirements may match a check-in document even if it uses different terminology.

**Cost and trade-offs:**

- An embedding model and an additional dependency must be installed and maintained.
- The document chunks must be embedded, which adds preprocessing time and storage for the vectors.
- Query embedding adds computation and some retrieval latency.
- A hosted embedding API may introduce usage costs and a network dependency; a local model avoids per-request API charges but uses local compute and memory.
- Semantic retrieval still needs evaluation. It can improve these particular misses, but it does not guarantee that every query will retrieve the correct source.

A practical next experiment would be to keep the same evaluation set and chunk configurations, replace TF-IDF ranking with embedding-based similarity, and compare Hit@1 and Hit@3 against the baseline results in this report.

## 5. Conclusion

The default TF-IDF retriever (60 / 15) achieved **80.00% Hit@1** and **100.00% Hit@3** on the supplied evaluation set. It retrieved the correct source within the top three for every question, but two questions did not have the correct source ranked first. Semantic retrieval with sentence embeddings is a promising improvement because it can better handle differences in wording, although it introduces additional compute, storage, dependencies, and possibly API costs.


## Part F: Short Questions

### 1. Why can the agent calculate the correct extra baggage fee?

The agent can retrieve the baggage policy containing the extra-baggage
fee and then pass the relevant numbers to its calculator tool. The
calculator performs the arithmetic accurately instead of relying on the
language model to calculate mentally. Plain RAG may retrieve the correct
policy, but it can make arithmetic mistakes or give an approximate
result because it does not execute a separate calculation tool. This
makes the agent more reliable for questions that require both
information retrieval and calculation.

### 2. What should happen for the vegetarian-meal question?

The system should answer **"I don't know"** if the documents do not
contain information about vegetarian meals, rather than inventing an
answer. In plain RAG, the instruction in `build_prompt` tells the LLM to
say `"I don't know"` when the answer is not in the context. In the
agent, the same grounding rule should apply when it generates its final
answer from the retrieved observations. This prevents unsupported
answers.

### 3. One additional airline tool and a safety rule

I would add a flight-booking tool that allows the agent to search for
available flights and make reservations. A safety rule should require
the user's explicit confirmation of the selected flight, passenger
details, and final price before the tool creates a booking. The agent
must never purchase a ticket or make a reservation based only on its own
assumption. This helps prevent accidental bookings and unexpected
charges.

### 4. Why do graded tests use a fake LLM?

Fake LLMs make tests predictable because they return predefined
responses instead of generating different answers each time. They also
allow tests to run without an internet connection, API key, or paid API
usage. This makes automated grading faster and more reliable. It also
ensures that the tests evaluate our code's logic rather than differences
in a real model's responses.



