"""Mini Agentic RAG Assistant - starter code. Fill in every TODO.

Run the tests with:  pytest -q
"""
import ast
import json
from json import tool
import operator
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------- Part A: load and chunk ----------------

# def load_documents(folder):
#     """Read every .md file in `folder` -> list of {"source", "text"}, sorted by file name."""
#     # (Part A): read each .md file (sorted by name) into {"source": file name, "text": contents}.
#     raise NotImplementedError

def load_documents(folder):
    """Read every .md file in folder."""

    folder = Path(folder)

    documents = []

    for file in sorted(folder.glob("*.md")):

        content = file.read_text(encoding="utf-8")

        documents.append({
            "source": file.name,
            "text": content
        })

    return documents



# def chunk_text(text, chunk_size=60, overlap=15):
#     """Split text into chunks of `chunk_size` words; neighbours share `overlap` words."""
#     #(Part A): raise ValueError for bad sizes, split into words, then step by
#     # (chunk_size - overlap) words. Make sure the last word of the text is in the last chunk.
#     raise NotImplementedError

def chunk_text(text, chunk_size=60, overlap=15):
    """Split text into overlapping chunks."""

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk_size or overlap")

    words = text.split()

    chunks = []

    step = chunk_size - overlap

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = words[start:end]

        chunks.append(" ".join(chunk))

        # Stop when we have included the last word
        if end >= len(words):
            break

        start += step

    return chunks



# def build_chunks(docs, chunk_size=60, overlap=15):
#     """Chunk every document and keep track of where each chunk came from."""
#     # (Part A): call chunk_text on every document and return
#     # {"source", "chunk_id", "text"} for each chunk.
#     raise NotImplementedError


def build_chunks(docs, chunk_size=60, overlap=15):
    """Chunk every document and track its source."""

    all_chunks = []

    for doc in docs:

        chunks = chunk_text(
            doc["text"],
            chunk_size,
            overlap
        )

        for chunk_id, chunk in enumerate(chunks):

            all_chunks.append({
                "source": doc["source"],
                "chunk_id": chunk_id,
                "text": chunk
            })

    return all_chunks


# ---------------- Part B: retrieval ----------------

# class Retriever:
#     """TF-IDF retriever: turns chunks and queries into vectors, ranks by cosine similarity."""

#     def __init__(self, chunks):
#         # (Part B): store chunks, fit a TfidfVectorizer(stop_words="english") on the chunk texts.
#         raise NotImplementedError

#     def search(self, query, k=3):
#         # (Part B): vectorise the query, cosine_similarity against every chunk,
#         # return the top-k chunks (best first) with an extra "score" key.
#         raise NotImplementedError

class Retriever:
    """TF-IDF retriever."""

    def __init__(self, chunks):

        self.chunks = chunks

        self.vectorizer = TfidfVectorizer(
            stop_words="english"
        )

        texts = [chunk["text"] for chunk in chunks]

        self.matrix = self.vectorizer.fit_transform(texts)

    def search(self, query, k=3):

        query_vector = self.vectorizer.transform([query])

        scores = cosine_similarity(
            query_vector,
            self.matrix
        ).flatten()

        ranked_indices = scores.argsort()[::-1][:k]

        results = []

        for idx in ranked_indices:

            result = self.chunks[idx].copy()

            result["score"] = float(scores[idx])

            results.append(result)

        return results


# ---------------- Part C: grounded answer ----------------

# def build_prompt(question, results):
#     """Prompt that forces the LLM to answer only from the retrieved context, with citations."""
#     # (Part C): put the retrieved chunks (with their [source]) and the question in a prompt.
#     # Tell the model to use ONLY the context, cite sources, and say "I don't know" otherwise.
#     raise NotImplementedError

def build_prompt(question, results):
    context = "\n\n".join(
        f"Source: {result['source']}\n"
        f"Content: {result['text']}"
        for result in results
    )

    prompt = f"""
You are a helpful airline support assistant.

Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know".
Cite your sources in your answer.

Context:
{context}

Question:
{question}

Answer:
"""
    return prompt
# def answer_question(question, retriever, llm, k=3):
#     """Classic RAG: retrieve -> build prompt -> generate."""
#     # (Part C): retrieve -> build_prompt -> llm(prompt)
#     raise NotImplementedError
# def answer_question(question, retriever, llm, k=3):
#     # 1. Retrieve relevant chunks
#     results = retriever.search(question, k=k)

#     # 2. Build prompt using retrieved chunks
#     prompt = build_prompt(question, results)

#     # 3. Send prompt to LLM
#     answer = llm.generate(prompt)

#     # 4. Return answer
#     return answer

def answer_question(question, retriever, llm, k=3):
    results = retriever.search(question, k=k)
    prompt = build_prompt(question, results)

    if callable(llm):
        answer = llm(prompt)
    else:
        answer = llm.generate(prompt)

    return answer


# ---------------- Part D: the agent ----------------

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.USub: operator.neg}


def calculator(expression):
    """Safely evaluate + - * / and brackets on numbers. Never uses eval()."""
    def walk(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.operand))
        raise ValueError(f"unsupported expression: {expression!r}")

    try:
        result = walk(ast.parse(expression.replace(",", ""), mode="eval").body)
    except (SyntaxError, ZeroDivisionError) as err:
        raise ValueError(f"bad expression: {expression!r}") from err
    return str(int(result)) if float(result).is_integer() else str(round(result, 2))


AGENT_INSTRUCTIONS = """You are the Ravi Skyways assistant. You can use tools.
Reply with ONE JSON object and nothing else, in this form:
{"tool": "<search | calculator | final_answer>", "input": "<text>"}

Tools:
- search: look up airline policy. input = a short search query.
- calculator: do arithmetic. input = an expression like 5 * 1500.
- final_answer: give the answer to the customer. input = your answer, citing sources.

Rules: search before stating any policy fact. Use the calculator for any arithmetic.
"""


# def parse_action(text):
#     """Pull the JSON action out of the LLM reply (it may wrap it in ```json fences)."""
#     # (Part D): find the {...} in the text, json.loads it, and raise ValueError if the
#     # tool is not one of search / calculator / final_answer or "input" is missing.
#     raise NotImplementedError
def parse_action(text):
    """Pull the JSON action out of the LLM reply."""

    match = re.search(r"\{.*\}", text, re.DOTALL)

    if not match:
        raise ValueError("No JSON found")

    try:
        action = json.loads(match.group())
    except json.JSONDecodeError:
        raise ValueError("Invalid JSON")

    if action.get("tool") not in [
        "search",
        "calculator",
        "final_answer"
    ]:
        raise ValueError("Invalid tool")

    if "input" not in action:
        raise ValueError("Missing input")

    return action


# def run_agent(question, retriever, llm, max_steps=5, k=3):
#     """Think -> act -> observe loop. Returns {"answer": str, "steps": list of dicts}."""
#     # (Part D): loop at most max_steps times:
#     #   1. build a prompt: AGENT_INSTRUCTIONS + question + every earlier Action/Observation
#     #   2. action = parse_action(llm(prompt)); on ValueError record an "error" step and continue
#     #   3. final_answer -> return {"answer": ..., "steps": steps}
#     #   4. search -> retriever.search;  calculator -> calculator(); save the observation
#     # If the loop ends, return the step-limit message (see the tests for the wording).
#     raise NotImplementedError
def run_agent(question, retriever, llm, max_steps=5, k=3):
    steps = []

    for step_number in range(max_steps):

        # 1. Build conversation history
        history = ""

        for step in steps:
            history += (
                f"\nAction: {step['tool']}"
                f"\nInput: {step.get('input', '')}"
                f"\nObservation: {step['observation']}\n"
            )

        prompt = (
            AGENT_INSTRUCTIONS
            + f"\nQuestion: {question}\n"
            + history
            + "\nWhat is your next action?"
        )

        # 2. Ask LLM to choose an action
        try:
            response = llm(prompt)
            action = parse_action(response)

        except ValueError as err:
            steps.append({
                "tool": "error",
                "input": "",
                "observation": str(err)
            })
            continue

        tool = action["tool"]
        tool_input = action["input"]

        # 3. Final answer
        if tool == "final_answer":
            return {
                "answer": tool_input,
                "steps": steps
            }

        # 4. Search tool
        elif tool == "search":
            results = retriever.search(tool_input, k=k)

            observation = "\n".join(
                f"Source: {result['source']}\n"
                f"Content: {result['text']}"
                for result in results
            )

        # 5. Calculator tool
        elif tool == "calculator":
            try:
                observation = calculator(tool_input)
            except ValueError as err:
                observation = f"Calculator error: {err}"

        # 6. Save the step
        steps.append({
            "tool": tool,
            "input": tool_input,
            "observation": observation
        })

    # 7. Step limit reached
    return {
        "answer": "Agent stopped because it reached the step limit.",
        "steps": steps
    }
# ---------------- Part E: evaluation ----------------

# def hit_rate(retriever, eval_set, k=3):
#     """Share of questions whose expected source appears in the top-k results."""
#     #(Part E): fraction of eval questions whose expected source is in the top-k results.
#     raise NotImplementedError
def hit_rate(retriever, eval_set, k=3):
    hits = 0

    for item in eval_set:
        question = item["question"]
        expected_source = item["source"]

        results = retriever.search(question, k=k)

        retrieved_sources = [
            result["source"] for result in results
        ]

        if expected_source in retrieved_sources:
            hits += 1

    return hits / len(eval_set) if eval_set else 0.0 