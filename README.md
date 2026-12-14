# Multi-Tenant AI Customer Support Platform

A domain-agnostic AI customer support platform for organizations in any industry or sector. Admins create companies, load company-specific FAQs and policies, and provide a support email. Customers then select a company and receive answers grounded in that company's knowledge base.

The application uses LangGraph to orchestrate FAQ, document-grounded RAG, escalation, and response-guardrail agents. Groq is the primary LLM provider; Google Gemini is the fallback. Companies and escalation tickets are stored in SQLite, and each company has isolated ChromaDB FAQ and document collections.

## Features

### User Chat Space

- Select a company from the tenant registry.
- Use FAQ quick-starter chips populated from that company's indexed FAQ records.
- Ask questions through text or voice. Responses can be played with generated or browser speech.
- Follow the FAQ-first workflow: a verified FAQ answer returns immediately; lower-confidence FAQ matches continue to policy-document RAG, then escalation when the documents do not answer the question.
- Open the debug trace panel to inspect the selected agent, route, confidence, source, and FAQ candidate details.

### Admin Portal

- Sign in with the configured admin username and password.
- Create and delete companies for any industry or sector.
- Set company welcome text and escalation support email.
- Upload and index company-specific FAQ `.csv` files and policy `.pdf`/`.txt` files.
- View user-chat escalation tickets, update ticket status, or delete tickets. Deleting a company also removes its tickets and tenant collections.

### Retrieval and escalation

- FAQ and policy retrieval use isolated ChromaDB collections named `faq_<company_slug>` and `docs_<company_slug>` (for example, `faq_kaveri_care_multispecialty_hospital`). Company selection is passed through the frontend, LangGraph, FAQ agent, and RAG agent; selected tenants do not query the global collections.
- FAQ ranking combines multilingual semantic embeddings, `rank-bm25`, and token overlap to boost exact keyword matches. Detected non-English queries use semantic confidence for threshold decisions; multilingual embeddings also support transliterated Tanglish/Hinglish FAQ content when it is included in a company's uploads.
- Normal answers are cached in memory per company and query. Escalations bypass that answer cache so each handoff gets a fresh ticket and current chat context.
- Explicit human, manager, or agent requests receive a confident handoff. Complaint and dispute escalations receive an empathetic priority response. Low-confidence escalations explain that the uploaded FAQ and policy documents did not provide a reliable answer.
- The escalation card includes a topic selector (General, Billing, Urgent, Complaint), optional contact and callback-window inputs, and editable To, Subject, and Body fields. Users can open a `mailto:` draft or send through optional SMTP configuration. Recent user messages are included in the draft, and its edited subject/body are saved to the ticket.

## Project structure

```text
.
├── agents/
│   ├── escalation_agent.py   # Handoff reasons, ticket and email draft generation
│   ├── faq_agent.py          # FAQ retrieval, thresholds, and localization
│   ├── guardrails.py         # Response validation
│   ├── orchestrator.py       # LangGraph routing and answer cache
│   └── rag_agent.py          # Policy-document retrieval and grounded answers
├── api/
│   └── index.py              # FastAPI deployment entry point
├── data/
│   ├── companies/            # Uploaded tenant files (ignored by Git)
│   ├── documents/            # Included sample policy documents
│   ├── faqs.csv              # Included sample FAQ data
│   └── tenants.db            # SQLite company registry and tickets (ignored by Git)
├── evaluation/
│   ├── benchmark.json
│   └── evaluate.py
├── frontend/
│   └── app.py                # Streamlit User Chat Space and Admin Portal
├── tests/                    # Pytest suite (42 tests)
├── utils/
│   ├── config.py             # Environment settings and defaults
│   ├── document_loader.py    # CSV, PDF, and TXT ingestion/chunking
│   ├── embeddings.py         # Multilingual sentence embeddings
│   ├── llm.py                # Groq primary and Gemini fallback
│   ├── logging_utils.py      # Structured application logging
│   ├── realtime_voice.py     # Realtime voice support
│   ├── speech.py             # Speech transcription
│   ├── tenant_db.py          # SQLite registry and escalation ticket helpers
│   ├── text_to_speech.py     # Spoken response generation
│   ├── vectorstore.py        # ChromaDB indexing, hybrid retrieval, and cache
│   └── voice_pipeline.py     # Voice request workflow
├── vectorstore/chroma/       # Persistent vector data (ignored by Git)
├── .env.example              # Environment template
├── main.py                   # CLI entry point
├── requirements.txt
├── run_app.py
└── server.py                 # FastAPI application
```

The included `data/faqs.csv` and `data/documents/online_marketplace_policy.txt` are example/sample content. The Streamlit tenant workflow starts without a seeded company; admins add their own company and upload its knowledge base. The SQLite registry is managed by `utils/tenant_db.py` and stored at `data/tenants.db`. Both that database and uploaded files under `data/companies/` are ignored by Git.

## Environment variables

Copy `.env.example` to `.env`, then add provider API keys. Model names, thresholds, and other values below match the checked-in template.

| Variable | `.env.example` value | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | placeholder | Groq primary provider key |
| `GEMINI_API_KEY` | placeholder | Google Gemini fallback key |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Primary Groq model |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Gemini fallback model |
| `EMBEDDING_MODEL_NAME` | `paraphrase-multilingual-mpnet-base-v2` | FAQ and document embedding model |
| `FAQ_THRESHOLD` | `0.75` | FAQ confidence threshold |
| `MULTILINGUAL_FAQ_THRESHOLD` | config fallback `0.55` | FAQ confidence threshold for detected non-English input |
| `RAG_THRESHOLD` | `0.65` | Document retrieval confidence threshold |
| `MULTILINGUAL_RAG_THRESHOLD` | config fallback `0.55` | RAG confidence threshold for detected non-English input |
| `TOP_K` | `4` | Number of document chunks retrieved |
| `DEBUG_MODE` | `false` | Debug configuration flag |
| `ADMIN_USERNAME` | `admin` | Admin Portal login username |
| `ADMIN_PASSWORD` | `admin123` | Admin Portal login password; change before deployment |
| `SMTP_HOST` | empty | Optional SMTP server; enables the SMTP send button when set |
| `SMTP_PORT` | `587` | SMTP server port |
| `SMTP_USERNAME` | empty | Optional SMTP authentication username |
| `SMTP_PASSWORD` | empty | Optional SMTP authentication password |
| `SMTP_FROM` | empty | Optional sender address; falls back to `SMTP_USERNAME` |

Configuration fallback values are defined in `utils/config.py`.

## Install and run

Python 3.11 is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate
pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run frontend/app.py
```

For Linux or macOS, activate the environment with `source .venv/bin/activate` and copy the template with `cp .env.example .env`.

Run the tests with:

```bash
pytest -q
```

The current suite contains **42 passing tests**. The project also includes `python main.py` for CLI diagnostics and `python evaluation/evaluate.py` for the offline routing benchmark. Add `--workflow` to evaluate the live orchestrator; live LLM answers require a configured provider key.

## Deployment notes

Run the Streamlit frontend on a Python host and provide the environment variables listed above. Multi-tenant ChromaDB and SQLite state need persistent storage; ephemeral/serverless filesystems are not suitable for the live company registry and uploaded knowledge. The FastAPI deployment entry point is `api/index.py`; the local development server is `server.py`.

Never commit real API keys or tenant uploads. If a credential has been exposed, revoke and replace it.
