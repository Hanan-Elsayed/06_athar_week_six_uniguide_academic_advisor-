# UniGuide — Academic Advisor Agent

A Streamlit application implementing **Emma**, an academic-advising assistant
for a fictional university (Northstar University). Emma combines a chat
interface, two agent tools, and a hand-built Retrieval-Augmented Generation
(RAG) pipeline — no agent/RAG framework is used; the message loop, chunking,
retrieval, and tool-calling loop are all implemented directly in this repo.

## Features

- **Chat interface** (Streamlit) with persistent conversation history until
  "New Conversation" is clicked.
- **Sidebar controls**: editable system prompt, temperature, max output tokens.
- **Two agent tools**:
  - `search_university_docs` — RAG search over the uploaded knowledge base.
  - `calculate_gpa` — GPA calculator (`sum(grade_points * credits) / sum(credits)`),
    no `eval()`.
- **RAG pipeline**, built from scratch:
  `document_loader.py` (DOCX/TXT text + heading extraction) →
  `chunking.py` (paragraph-aware chunking with overlap) →
  `embeddings.py` (OpenAI embeddings) →
  `retrieval.py` (in-memory vector store, cosine similarity, saved to
  `data/index/`).
- **Grounded answers**: university-specific questions are only answered from
  retrieved document chunks, with the source document + section shown. If
  nothing relevant is found, Emma says so and points to the Academic
  Advising Office instead of guessing.

## Project structure

```
uniguide/
├── app.py                  # Streamlit interface
├── agent.py                # Conversation state + tool-calling loop
├── tools.py                # GPA calculator and RAG search tool
├── rag/
│   ├── document_loader.py  # Extract text (and headings) from documents
│   ├── chunking.py         # Split text into overlapping chunks
│   ├── embeddings.py       # OpenAI embeddings wrapper
│   └── retrieval.py        # In-memory vector store + cosine-similarity search
├── data/                   # Sample document + saved index (data/index/)
├── screenshots/            # Screenshots of the working app
├── .streamlit/config.toml  # UI theme (purple)
├── .env.example            # Variable names only, no real keys
├── .env                    # Local secrets (NOT committed — see .gitignore)
└── requirements.txt
```

## Setup

1. **Create a virtual environment and install dependencies:**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Configure your API key:**

   ```bash
   cp .env.example .env
   ```

   Then edit `.env` and set:

   ```
   OPENAI_API_KEY=your-key-here
   OPENAI_BASE_URL=https://api.openai.com/v1
   CHAT_MODEL=gpt-6-luna          # or any chat model your key has access to
   EMBEDDING_MODEL=text-embedding-3-small
   REASONING_EFFORT=none          # required for gpt-6-luna; leave empty for models like gpt-4o-mini
   ```

   `gpt-6-luna` only allows function tools on the chat-completions endpoint
   when reasoning is turned off, which is what `REASONING_EFFORT=none` does.
   Models that do not support reasoning reject this parameter, so leave it
   empty for them.

   `.env` is in `.gitignore` and must never be committed. `.env.example`
   contains variable names only.

3. **Run the app:**

   ```bash
   streamlit run app.py
   ```

## Using it

1. In the sidebar, upload the sample document
   (`data/Computer_Science_Student_Guide_Sample.docx`). It will be extracted,
   chunked, embedded, and indexed — you'll see a confirmation with the
   number of chunks created.
2. Ask a question in the chat box, for example:
   - "What is the minimum attendance requirement?" → Emma calls
     `search_university_docs` and answers **75%**, citing the section.
   - "Calculate my GPA: 3.7 in a 3-credit course and 3.0 in another
     3-credit course." → Emma calls `calculate_gpa` and answers **3.35**.
   - "What is the university's scholarship policy?" → Emma reports that the
     document does not contain this information and points you to the
     Academic Advising Office.
   - "Hello, my name is Sara. I am a second-year student." → Emma responds
     naturally and remembers this for the rest of the conversation.
3. Expand **"Tool activity (debug)"** under any answer to see which tool was
   called, with what arguments, and what it returned — useful for
   demonstrating the agent's decision process.
4. Click **"New Conversation"** to clear the chat history (the document
   index is not cleared, so you don't need to re-upload).

## How the agent decides what to do

`agent.py` sends the full message history plus the two tool specs
(`tools.py`) to the chat-completions endpoint with `tool_choice="auto"`.
The model itself decides, per message, whether to:

- answer directly (e.g. a greeting),
- call `search_university_docs` (any university-specific question), or
- call `calculate_gpa` (a GPA request).

If the model requests a tool call, `agent.py` runs the corresponding Python
function in `tools.py`, appends the tool's JSON result to the message
history as a `role: "tool"` message, and sends the conversation back to the
model so it can produce a final, grounded answer. This loop can repeat
(bounded by `MAX_TOOL_ITERATIONS`) if more than one tool call is needed.

## How retrieval works

1. `document_loader.py` walks the DOCX body in order, splitting it into
   sections by heading (tables are flattened to readable pipe-separated
   rows and attached to the section they appear in).
2. `chunking.py` greedily packs each section's paragraphs into chunks of
   up to ~600 characters, with a small overlap between consecutive chunks
   so context isn't lost at a boundary.
3. `embeddings.py` sends each chunk to the OpenAI embeddings endpoint.
4. `retrieval.py` stores the resulting vectors in memory (and persists them
   to `data/index/`), and answers a query by embedding it and ranking all
   chunks by cosine similarity, returning the top matches with their
   source document and section heading.

## Notes

- No agent/RAG framework (LangChain, LlamaIndex, CrewAI, etc.) is used
  anywhere in this project.
- No real API key is committed; `.env` is git-ignored.
- `calculate_gpa` is plain arithmetic — `eval()` is never used on
  model-generated text.
- PDF/TXT upload beyond the sample DOCX can be added by extending
  `load_document()` in `rag/document_loader.py`; `.txt` is already supported.
