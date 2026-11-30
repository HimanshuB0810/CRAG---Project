# 🔎 Corrective RAG (CRAG) with LangGraph & Streamlit
 
A modular, inspectable implementation of **Corrective Retrieval-Augmented Generation (CRAG)**, built with **LangGraph**, **FAISS**, **Gemini embeddings**, **Groq-hosted LLMs**, **Tavily web search** and a **Streamlit** front end.
 
Upload a PDF, ask a question, and watch the pipeline decide whether your document is good enough to answer from, or whether it needs to go to the web for help. Every intermediate step (retrieved chunks, evaluator verdict, rewritten query, web results, sentence-level filtering, final context) is visible in the UI.
 
> **Paper:** Yan, S.-Q., Gu, J.-C., Zhu, Y., Ling, Z.-H. *Corrective Retrieval Augmented Generation.* [arXiv:2401.15884](https://arxiv.org/abs/2401.15884) ([PDF](https://arxiv.org/pdf/2401.15884)), 2024.
 
---
 
## Table of contents
 
1. [Why CRAG?](#-why-crag)
2. [Paper architecture](#-paper-architecture)
3. [How this project follows the paper](#-how-this-project-follows-the-paper)
4. [Pipeline in this project](#-pipeline-in-this-project)
5. [Demo](#-demo)
6. [Features](#-features)
7. [Tech stack](#-tech-stack)
8. [Project structure](#-project-structure)
9. [Getting started](#-getting-started)
10. [Configuration](#-configuration)
11. [Code walkthrough](#-code-walkthrough)
12. [Known limitations](#-known-limitations)
13. [Troubleshooting](#-troubleshooting)
14. [Roadmap](#-roadmap)
15. [Citation](#-citation)
16. [Author](#-author)
---
 
## 💡 Why CRAG?
 
Standard RAG blindly trusts whatever the retriever returns. If retrieval is poor, irrelevant text goes straight into the prompt and the LLM either hallucinates or gives a wrong answer with confidence.
 
CRAG, proposed in the paper above, adds a *self-correcting* layer on top of ordinary RAG:
 
1. A **retrieval evaluator** scores how relevant the retrieved documents are to the question.
2. Depending on the score, one of **three actions** is triggered: *Correct*, *Incorrect* or *Ambiguous*.
3. When the local knowledge is weak, CRAG **falls back to web search** to get fresh, external knowledge.
4. A **decompose-then-recompose** step breaks documents into small "knowledge strips", throws away the irrelevant ones, and rebuilds a clean, focused context for the generator.
The result is a pipeline that is far less sensitive to bad retrieval, which is exactly what this project lets you see and experiment with.
 
---
 
## 📐 Paper architecture
 
The figure below is the CRAG overview from the original paper (Figure 2): the retrieval evaluator, the three triggered actions, knowledge refinement (decompose-then-recompose) and knowledge searching (web search).
 
<p align="center">
  <img src="img/CRAG_architecture.png" alt="CRAG architecture overview, Figure 2 of Yan et al., 2024" width="850">
</p>
<p align="center"><em>Figure: CRAG inference overview. Source: Yan et al., "Corrective Retrieval Augmented Generation", <a href="https://arxiv.org/abs/2401.15884">arXiv:2401.15884</a>. All credit for the figure belongs to the paper's authors.</em></p>
---
 
## 📄 How this project follows the paper
 
This project implements the **same structure as the CRAG paper** ([arXiv:2401.15884](https://arxiv.org/pdf/2401.15884)): retrieve → evaluate → choose an action → (optionally) search the web → refine knowledge → generate.
 
| CRAG component (paper) | What the paper does | What this project does | Where |
| --- | --- | --- | --- |
| **Retriever** | Retrieves documents for the query | FAISS similarity search over PDF chunks, `k = 4` | `crag/ingestion.py`, `crag/nodes.py` → `retrieve` |
| **Retrieval evaluator** | Fine-tuned T5-large (~0.77B) scores each query–document pair | An **LLM-as-evaluator** (Groq) returns a relevance score in `[0, 1]` plus a short reason for each chunk | `crag/chains.py` → `DocEvalScore`, `crag/nodes.py` → `eval_each_doc_node` |
| **Correct action** | At least one document is confident enough → refine internal knowledge | If any chunk scores `> 0.3`, verdict is `CORRECT`; only the good chunks are kept and refined | `eval_each_doc_node`, `route_after_eval` |
| **Incorrect action** | All documents are poor → discard them and use web search | If all chunks score `< 0.3`, verdict is `INCORRECT`; local docs are discarded and web results are used | `eval_each_doc_node`, `refine` |
| **Ambiguous action** | Evaluator is unsure → combine internal and web knowledge | Verdict `AMBIGIOUS` (spelling as used in code): good local docs **and** web docs are merged | `eval_each_doc_node`, `refine` |
| **Query rewriting for web search** | An LLM rewrites the input into a keyword-style search query | An LLM rewrites the question into a concise web query (JSON mode) | `crag/chains.py` → `WebQuery`, `query_rewrite_node` |
| **Web search** | Search API returns pages, content is extracted | **Tavily** search, up to 5 results, converted into LangChain `Document`s | `web_search_tool` |
| **Decompose-then-recompose** | Split docs into knowledge strips, score strips, drop irrelevant ones, recompose in original order | Context is split into sentences ("strips"); an LLM filter keeps/drops each one; kept sentences are joined in original order | `decompose_to_sentences`, `refine` |
| **Generator** | Any LLM generates from the refined knowledge | `openai/gpt-oss-120b` on Groq answers **only** from the refined context (or says it doesn't know) | `generate`, `answer_prompt` |
 
### Intentional differences from the paper
 
This is a practical, API-driven re-implementation rather than an exact reproduction of the paper's experiments. Be aware of these differences:
 
- **Evaluator:** the paper trains a lightweight T5-large evaluator; this project uses a prompted LLM, so no fine-tuning is needed.
- **Thresholds:** the paper uses an upper and a lower confidence threshold. In this project `UPPER_TH = 0.7` is defined in `crag/config.py` but is **not used** in the routing logic; only `LOWER_TH = 0.3` is. Consequently any chunk scoring above `0.3` yields `CORRECT`, and the `AMBIGIOUS` branch is only reached when no score is above `0.3` and at least one equals exactly `0.3`.
- **Web search:** the paper prefers Wikipedia pages and extracts page content; this project uses Tavily's returned snippets/content directly.
- **Strip granularity:** knowledge strips here are sentences (longer than 20 characters), scored by an LLM keep/drop filter.
- **No benchmark evaluation:** the paper reports results on PopQA, Biography, PubHealth and Arc-Challenge; this repository is an interactive application, not a benchmark harness.
---
 
## 🧭 Pipeline in this project
 
```mermaid
flowchart TD
    A[📄 PDF upload] --> B[Load pages + split into chunks<br/>900 chars / 150 overlap]
    B --> C[Gemini embeddings → FAISS index]
    Q[❓ User question] --> D[Retrieve top-4 chunks]
    C --> D
    D --> E{LLM evaluator<br/>scores each chunk 0–1}
    E -- "any score > 0.3<br/>CORRECT" --> R[Refine: decompose into sentences<br/>→ LLM keep/drop filter]
    E -- "all scores < 0.3<br/>INCORRECT" --> W1[Rewrite question<br/>as web query]
    E -- "no score > 0.3, some = 0.3<br/>AMBIGIOUS" --> W1
    W1 --> W2[Tavily web search<br/>max 5 results]
    W2 --> R
    R --> G[Generate answer from<br/>refined context only]
    G --> O[✅ Answer + full pipeline trace in UI]
```
 
**What goes into the refinement step depends on the verdict:**
 
| Verdict | Context sent to the sentence filter |
| --- | --- |
| `CORRECT` | Only the relevant local chunks (`good_docs`) |
| `INCORRECT` | Only web results (`web_docs`) |
| `AMBIGIOUS` | Relevant local chunks **plus** web results |
 
The LangGraph wiring (`crag/graph.py`):
 
```text
START → retrieve → eval_each_doc_node ─┬─ (CORRECT) ────────────────────────→ refine → generate → END
                                       └─ (otherwise) → query_rewrite_node → web_search_tool ─┘
```
 
---
 
## 🖼️ Demo
 
<p align="center">
  <img src="img/Streamlit_Output.png" alt="Streamlit UI showing the answer, evaluator verdict and pipeline inspection panels" width="850">
</p>
<p align="center"><em>Streamlit output screen: final answer, evaluator verdict, metrics, and expandable panels for every stage of the pipeline (sample run).</em></p>
The output page contains:
 
- **Answer**: the generated response, rendered as Markdown.
- **Document evaluation**: the verdict (`CORRECT` / `INCORRECT` / `AMBIGIOUS`) and the reason for it.
- **Metrics**: number of retrieved chunks and number of sentences retained after filtering.
- **Expandable inspection panels**
  1. *Retrieved documents*: the raw top-4 chunks with their metadata (source file, page).
  2. *Documents retained by the evaluator*: the chunks that passed the relevance threshold.
  3. *Web search details*: the rewritten query and every Tavily result (shows "Not used" when the local documents were good enough).
  4. *Sentence-level refinement*: all decomposed sentences and the subset the filter kept.
  5. *Final refined context*: exactly what the generator saw.
---
 
## ✨ Features
 
- 📄 **PDF question answering**: upload any text-based PDF and query it.
- 🧠 **Corrective retrieval**: per-chunk LLM relevance scoring with three-way verdict logic.
- 🌐 **Automatic web fallback**: query rewriting plus Tavily search when local evidence is weak.
- ✂️ **Knowledge refinement**: sentence-level decompose-then-recompose filtering.
- 🛡️ **Grounded answers**: the generator is instructed to answer only from the refined context and to say it doesn't know otherwise.
- 🔍 **Full transparency**: every stage of the workflow is shown in the UI, which is ideal for learning, debugging and demos.
- 🧩 **Modular code**: ingestion, chains, nodes, state and graph live in separate files, so each part is easy to swap.
- 🧾 **Structured outputs**: evaluator, filter and rewriter use Pydantic schemas with JSON mode for reliable parsing.
---
 
## 🛠️ Tech stack
 
| Layer | Technology |
| --- | --- |
| UI | [Streamlit](https://streamlit.io/) |
| Orchestration | [LangGraph](https://langchain-ai.github.io/langgraph/) (`StateGraph`) |
| LLM framework | [LangChain](https://www.langchain.com/) (`langchain`, `langchain-core`, `langchain-community`, `langchain-text-splitters`) |
| Chat model | `openai/gpt-oss-120b` served by [Groq](https://groq.com/) (`langchain-groq`) |
| Embeddings | `gemini-embedding-2-preview` via Google Generative AI (`langchain-google-genai`) |
| Vector store | [FAISS](https://github.com/facebookresearch/faiss) (`faiss-cpu`) |
| Web search | [Tavily](https://tavily.com/) (`tavily-python`) |
| PDF parsing | `pypdf` through `PyPDFLoader` |
| Validation | Pydantic |
| Config | `python-dotenv` |
 
---
 
## 📁 Project structure
 
```text
CRAG_Streamlit_Project/
├── app.py                  # Streamlit UI: upload, run, and inspect the pipeline
├── crag/
│   ├── __init__.py
│   ├── config.py           # Models, chunking, thresholds, env validation
│   ├── ingestion.py        # PDF → chunks → Gemini embeddings → FAISS
│   ├── state.py            # CRAGState (TypedDict shared by all nodes)
│   ├── chains.py           # LLM builder, Pydantic schemas, prompts/chains
│   ├── nodes.py            # Graph nodes + routing function
│   └── graph.py            # LangGraph assembly and compilation
├── assets/
│   ├── crag_paper_architecture.png   # Figure from the CRAG paper
│   └── streamlit_output.png          # Screenshot of the Streamlit UI
├── .env.example            # Template for required API keys
├── .gitignore
├── requirements.txt
└── README.md
```
 
---
 
## 🚀 Getting started
 
### Prerequisites
 
- **Python 3.10+**
- API keys for:
  - [Groq](https://console.groq.com/) → `GROQ_API_KEY`
  - [Google AI Studio](https://aistudio.google.com/) → `GOOGLE_API_KEY` (used for embeddings)
  - [Tavily](https://tavily.com/) → `TAVILY_API_KEY`
### 1. Clone and create a virtual environment
 
```bash
git clone <your-repository-url>
cd CRAG_Streamlit_Project
 
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows (PowerShell / cmd)
```
 
### 2. Install dependencies
 
```bash
pip install -r requirements.txt
```
 
### 3. Add your API keys
 
```bash
cp .env.example .env             # Windows: copy .env.example .env
```
 
Then edit `.env`:
 
```env
GROQ_API_KEY=your_groq_api_key
GOOGLE_API_KEY=your_google_api_key
TAVILY_API_KEY=your_tavily_api_key
```
 
> 🔒 `.env` is git-ignored. Never commit it, paste keys into source code, or show them in screenshots.
 
### 4. Run the app
 
```bash
streamlit run app.py
```
 
Open the URL Streamlit prints (usually <http://localhost:8501>).
 
### 5. Use it
 
1. Upload a PDF.
2. Type a question.
3. Click **Run CRAG**.
4. Read the answer, then expand the panels to see how the pipeline reached it.
### Try these two experiments
 
| Goal | What to ask | Expected behaviour |
| --- | --- | --- |
| See the **Correct** path | A question your PDF clearly answers | Verdict `CORRECT`; "Web search details" shows *Not used* |
| See the **corrective web fallback** | A question the PDF has nothing to do with (e.g. a current-events question) | Verdict `INCORRECT`; a rewritten query and Tavily results appear and are used as the context |
 
---
 
## ⚙️ Configuration
 
All tunable values live in [`crag/config.py`](crag/config.py):
 
| Setting | Default | Meaning |
| --- | --- | --- |
| `EMBEDDING_MODEL` | `gemini-embedding-2-preview` | Embedding model for FAISS |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Groq chat model (evaluator, rewriter, filter, generator) |
| `RETRIEVAL_K` | `4` | Chunks retrieved per question* |
| `CHUNK_SIZE` | `900` | Characters per chunk |
| `CHUNK_OVERLAP` | `150` | Overlap between chunks |
| `LOWER_TH` | `0.3` | Relevance threshold used for routing |
| `UPPER_TH` | `0.7` | Defined but not used in routing (see [differences](#intentional-differences-from-the-paper)) |
| `TAVILY_MAX_RESULTS` | `5` | Max web results per search |
 
\* `app.py` currently passes `k=4` to the retriever directly; change it there as well if you change `RETRIEVAL_K`.
 
The LLM runs at `temperature=0` for deterministic scoring and filtering.
 
### The shared state
 
All nodes read and write a single `CRAGState` ([`crag/state.py`](crag/state.py)):
 
| Key | Type | Purpose |
| --- | --- | --- |
| `question` | `str` | User question |
| `docs` | `List[Document]` | Raw retrieved chunks |
| `good_docs` | `List[Document]` | Chunks that passed the evaluator |
| `verdict` | `str` | `CORRECT`, `INCORRECT` or `AMBIGIOUS` |
| `reason` | `str` | Human-readable explanation of the verdict |
| `web_query` | `str` | Rewritten search query |
| `web_docs` | `List[Document]` | Tavily results as documents |
| `strips` | `List[str]` | All decomposed sentences |
| `kept_strips` | `List[str]` | Sentences kept by the filter |
| `refined_context` | `str` | Final context given to the generator |
| `answer` | `str` | Generated answer |
 
---
 
## 🔬 Code walkthrough
 
### `crag/ingestion.py`
`build_vector_store(pdf_path)` loads the PDF with `PyPDFLoader`, splits it with `RecursiveCharacterTextSplitter` (900 / 150), embeds the chunks with Gemini embeddings, and builds a FAISS index. It returns the store plus page and chunk counts, and raises a clear error if no text could be extracted (e.g. scanned PDFs).
 
### `crag/chains.py`
Defines the Pydantic output schemas (`DocEvalScore`, `KeepOrDrop`, `WebQuery`) and builds the LLM chains using `with_structured_output(..., method="json_mode")`:
 
- **Evaluator chain**: question + chunk → `{score, reason}`
- **Filter chain**: question + sentence → `{keep}`
- **Rewrite chain**: question → `{query}`
- **Answer prompt**: "Answer only using the provided context. If the answer is not supported, say you don't know."
### `crag/nodes.py`
Contains the graph nodes, created through the `create_nodes(retriever, llm, chains)` factory:
 
| Node | Role |
| --- | --- |
| `retrieve` | FAISS top-k retrieval |
| `eval_each_doc_node` | Scores every chunk and sets `verdict`, `reason`, `good_docs` |
| `query_rewrite_node` | Produces the web search query |
| `web_search_tool` | Runs Tavily and wraps results as `Document`s |
| `refine` | Picks context by verdict, decomposes into sentences, filters them |
| `generate` | Produces the final answer |
 
`route_after_eval` sends `CORRECT` straight to `refine`; everything else goes through query rewriting and web search first.
 
### `crag/graph.py`
`build_crag_graph(retriever, llm)` registers the nodes, wires the edges and conditional routing, and returns the compiled LangGraph app.
 
### `app.py`
Handles upload, validates environment variables, builds the index from a temp file (deleted afterwards), runs the graph, and renders the answer, metrics and inspection panels.
 
---
 
## ⚠️ Known limitations
 
- **Index is rebuilt on every run.** `app.py` re-embeds the PDF each time you click **Run CRAG**. Caching the vector store (e.g. with `st.cache_resource`, keyed on the file hash) would make repeated questions much faster and cheaper.
- **Many LLM calls per query.** One evaluator call per chunk (4) plus one filter call per sentence means latency and API usage grow with context size.
- **Text-based PDFs only.** Scanned PDFs need OCR before they can be indexed.
- **Threshold logic is simplified** compared with the paper (see [differences](#intentional-differences-from-the-paper)), so the *Ambiguous* path is rarely reached.
- **LLM evaluator, not a trained one.** Scores are prompt-dependent and can vary between models.
- **Single document, in-memory index.** Nothing is persisted between sessions.
---
 
## 🧯 Troubleshooting
 
| Problem | Likely cause / fix |
| --- | --- |
| `Missing environment variables: ...` | `.env` is missing or incomplete. Make sure all three keys are set and the file sits in the project root. |
| `No text could be extracted from the uploaded PDF.` | The PDF is scanned/image-only. Run OCR first. |
| Structured-output / JSON errors | Model returned invalid JSON. Re-run, or try another Groq model in `LLM_MODEL`. |
| Embedding or `404 model not found` errors | `gemini-embedding-2-preview` is a preview model name and may change. Update `EMBEDDING_MODEL` to an available Gemini embedding model. |
| Tavily errors / empty web results | Check `TAVILY_API_KEY` and your plan quota. |
| `ModuleNotFoundError: crag` | Run `streamlit run app.py` from the project root. |
 
---
 
## 📚 Citation
 
If you use this project or build on the ideas behind it, please cite the original paper:
 
```bibtex
@article{yan2024corrective,
  title   = {Corrective Retrieval Augmented Generation},
  author  = {Yan, Shi-Qi and Gu, Jia-Chen and Zhu, Yun and Ling, Zhen-Hua},
  journal = {arXiv preprint arXiv:2401.15884},
  year    = {2024}
}
```
 
---
 
## 👤 Author
 
**Himanshu Borikar**: B.Tech Computer Technology, YCCE Nagpur. Working on Agentic AI, Generative AI and MLOps.
 
> This is an independent, educational implementation inspired by the CRAG paper and is not affiliated with its authors.
 