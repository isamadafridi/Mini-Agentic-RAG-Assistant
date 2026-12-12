# Mini Agentic RAG Assistant

A Python-based **Retrieval-Augmented Generation (RAG)** and **Agentic AI** project built as part of the AI Engineering Training supported by the **Pakistan Software Export Board (PSEB)**.

The project demonstrates how an AI assistant can retrieve information from a collection of documents and use tools to complete tasks that require more than text generation. The example assistant is designed for a fictional airline, **Ravi Skyways**.

## Project Overview

A traditional RAG system retrieves relevant document chunks and provides them to a language model as context. This project extends that workflow with a simple agent loop that can decide whether to search the documents or use a calculator.

### Main Features

- Load knowledge-base documents from a folder.
- Split documents into overlapping text chunks.
- Retrieve relevant chunks using TF-IDF and cosine similarity.
- Generate grounded answers using an LLM.
- Run an agentic **Think–Act–Observe** loop.
- Use a document-search tool and a calculator tool.
- Evaluate retrieval performance with Hit@1 and Hit@3.
- Run automated tests with a fake LLM, without depending on live model responses.

## How It Works

```text
                 User question
                       |
                       v
              Agent / RAG workflow
                       |
             +---------+---------+
             |                   |
             v                   v
       Search documents       Calculator
             |                   |
             v                   v
       TF-IDF retriever       Calculation
             |                   |
             +---------+---------+
                       |
                       v
              Observation / context
                       |
                       v
                LLM response
                       |
                       v
                 Final answer
```

### RAG Pipeline

1. **Load documents:** Read the knowledge-base files from `docs/`.
2. **Chunk text:** Split each document into smaller overlapping sections.
3. **Build the retriever:** Convert chunks into TF-IDF vectors.
4. **Retrieve context:** Compare a user's question with the chunks using cosine similarity.
5. **Generate an answer:** Give the retrieved context to the language model and instruct it to answer from that context. If the answer is not available, it should say, "I don't know."

### Agent Workflow

The agent follows a Think–Act–Observe pattern:

1. **Think:** The LLM decides which action is needed.
2. **Act:** The program executes the selected tool, such as document search or calculation.
3. **Observe:** The agent receives the tool result.
4. **Repeat or answer:** The agent can use the observation to decide its next step, or return a final answer.

The calculator evaluates supported arithmetic expressions using a restricted AST-based implementation rather than unrestricted `eval()`.

## Retrieval Evaluation

The retriever was evaluated using the questions in `eval_set.json`. **Hit@k** measures the percentage of evaluation questions for which the expected source document appears in the top *k* retrieved results.

| Chunk size / overlap | Number of chunks | Hit@1 | Hit@3 |
|---|---:|---:|---:|
| 20 / 5 | 37 | 70% | 90% |
| 40 / 10 | 20 | 80% | 80% |
| 60 / 15 (default) | 13 | 80% | 100% |
| 150 / 30 | 6 | 80% | 100% |

With the default configuration of **60 words per chunk and 15 words of overlap**, the retriever achieved **80% Hit@1** and **100% Hit@3** on the evaluation set.

These results are specific to this project's documents and evaluation questions; they should not be interpreted as a general benchmark.

## Tech Stack

- Python
- scikit-learn — TF-IDF vectorization and cosine similarity
- Google Gemini API — language-model responses in the live demo
- Google Gen AI Python SDK — Gemini API client
- pytest — automated testing

## Project Structure

The project is organized around the following files and folders. If your local filenames differ, update this section to match your repository.

```text
.
├── docs/                  # Ravi Skyways knowledge-base documents
├── rag_agent.py           # Document loading, chunking, retrieval, RAG and agent logic
├── llm.py                 # Gemini LLM integration
├── demo.py                # Live RAG and agent demonstration
├── evaluate_part_e.py     # Retrieval evaluation across chunk configurations
├── eval_set.json          # Evaluation questions and expected source documents
├── test_rag_agent.py      # Automated tests
├── requirements.txt       # Python dependencies
├── .env.example           # Example environment-variable configuration
├── .gitignore             # Files excluded from Git
└── README.md
```

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
cd YOUR-REPOSITORY
```

Replace the URL with your GitHub repository URL.

### 2. Create and Activate a Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Windows (Git Bash):**

```bash
python -m venv .venv
source .venv/Scripts/activate
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

If `python-dotenv` is not already included in `requirements.txt`, install it:

```bash
pip install python-dotenv
```

### 4. Configure the Gemini API Key

The live demo uses the Gemini API. Create an API key through [Google AI Studio](https://aistudio.google.com/apikey).

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_actual_api_key_here
```

Make sure `llm.py` loads the environment variables before reading the key. For example:

```python
from dotenv import load_dotenv

load_dotenv()
```

**Never commit your real API key to GitHub.** The `.env` file should be listed in `.gitignore`. If a key has accidentally been published, revoke it and generate a replacement.

An optional `.env.example` file can be committed with only a placeholder:

```env
GEMINI_API_KEY=your_api_key_here
```

### 5. Run the Live Demo

After installing dependencies and configuring your API key:

```bash
python demo.py
```

The demo asks sample Ravi Skyways questions and displays the plain RAG answer alongside the agent's tool-use steps and final answer.

The live demo may require an active internet connection and a working Gemini API key. API availability, quotas, and charges depend on your Google AI Studio account and current service terms.

## Run the Retrieval Evaluation

To evaluate the retriever with the provided evaluation set:

```bash
python evaluate_part_e.py
```

The script compares chunk-size and overlap configurations and reports:

- Number of generated chunks
- Hit@1
- Hit@3
- Questions for which the expected source was not ranked first under the default configuration

## Run the Tests

Run the automated test suite:

```bash
pytest -q test_rag_agent.py
```

The project test suite passed with **13 tests** in the development environment.

The tests use a fake LLM so that expected responses are controlled and repeatable. This helps test the application's logic without relying on live API calls, network availability, or API usage.

## Example Questions

The live demo includes questions such as:

- When does online check-in open?
- My Economy bag weighs 28 kg. How much extra will I pay?
- I am flying with my 9 kg dog and my 10-year-old flies alone next week. What are the total fees?
- Does Ravi Skyways serve vegetarian meals?

The assistant should avoid inventing information when the knowledge base does not contain the answer.

## Limitations and Future Improvements

This is a learning project and a small prototype, not a production airline booking system.

Possible improvements include:

- Replace or complement TF-IDF with semantic search using sentence embeddings.
- Add a vector database for larger knowledge bases.
- Improve retrieval with hybrid search and reranking.
- Add more tools, such as flight availability lookup, with explicit user confirmation before any booking or payment.
- Add stronger input validation, logging, monitoring, and error handling.
- Expand the evaluation set and measure answer quality as well as retrieval accuracy.
- Add safeguards so the assistant only provides information supported by approved airline policies.

## Learning Outcomes

Through this project, I practiced:

- Building a document-based RAG pipeline.
- Understanding chunk size and overlap.
- Implementing TF-IDF retrieval and cosine similarity.
- Connecting an LLM to retrieved context.
- Designing an agentic Think–Act–Observe loop.
- Integrating tools for search and arithmetic.
- Evaluating retrieval performance.
- Writing automated tests using a fake LLM.
- Managing API credentials through environment variables.

## Acknowledgements

This project was completed as part of the AI Engineering Training supported by the **Pakistan Software Export Board (PSEB)**.

Special thanks to **Sir Bilal Nadeem** and **TA Abdul Rehman** for their guidance and support throughout the training.

---

**Author:** Abdul Samad Afridi  
**Project:** Mini Agentic RAG Assistant  
**Training:** AI Engineering Training — PSEB
