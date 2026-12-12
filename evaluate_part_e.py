
import json

from rag_agent import (
    Retriever,
    load_documents,
    build_chunks,
    hit_rate
)

# 1. Load documents and evaluation questions
docs = load_documents("docs")

with open("eval_set.json", "r", encoding="utf-8") as f:
    eval_set = json.load(f)


# 2. Test different chunk configurations
configurations = [
    (20, 5),
    (40, 10),
    (60, 15),
    (150, 30)
]

print("\nPART E: RETRIEVAL EVALUATION")
print("=" * 65)

for chunk_size, overlap in configurations:

    # Build chunks
    chunks = build_chunks(
        docs,
        chunk_size=chunk_size,
        overlap=overlap
    )

    # Build a fresh retriever
    retriever = Retriever(chunks)

    # Calculate hit rates
    hit1 = hit_rate(retriever, eval_set, k=1)
    hit3 = hit_rate(retriever, eval_set, k=3)

    print(f"\nChunk size / overlap: {chunk_size} / {overlap}")
    print(f"Number of chunks: {len(chunks)}")
    print(f"Hit@1: {hit1:.2%}")
    print(f"Hit@3: {hit3:.2%}")


# 3. Find questions that fail at hit@1
print("\n\nDEFAULT CONFIGURATION: 60 / 15")
print("=" * 65)

default_chunks = build_chunks(docs, 60, 15)
default_retriever = Retriever(default_chunks)

for item in eval_set:

    question = item["question"]
    expected_source = item["source"]

    results = default_retriever.search(question, k=1)

    if not results or results[0]["source"] != expected_source:

        print("\nQuestion:", question)
        print("Expected:", expected_source)

        if results:
            print("Retrieved first:", results[0]["source"])
            print("Similarity score:", results[0]["score"])
        else:
            print("Retrieved first: No results")
