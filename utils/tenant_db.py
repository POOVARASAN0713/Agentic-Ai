"""SQLite-backed company registry and escalation ticket store."""
import re
import sqlite3
from pathlib import Path
from typing import Any

from utils.config import BASE_DIR

DB_PATH = BASE_DIR / "data" / "tenants.db"


def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _connect() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS companies (
            name TEXT NOT NULL, slug TEXT PRIMARY KEY, sector TEXT NOT NULL,
            support_email TEXT NOT NULL DEFAULT '', welcome_message TEXT NOT NULL DEFAULT '',
            faq_collection TEXT NOT NULL, doc_collection TEXT NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS escalation_tickets (
            ticket_id TEXT PRIMARY KEY, company_slug TEXT NOT NULL, user_query TEXT NOT NULL,
            reason TEXT NOT NULL, draft_subject TEXT NOT NULL, draft_body TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'open', created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            source TEXT NOT NULL DEFAULT 'system')""")
        columns = {row["name"] for row in db.execute("PRAGMA table_info(escalation_tickets)")}
        if "source" not in columns:
            db.execute("ALTER TABLE escalation_tickets ADD COLUMN source TEXT NOT NULL DEFAULT 'system'")


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "company"


def list_companies():
    init_db()
    with _connect() as db:
        return [dict(row) for row in db.execute("SELECT * FROM companies ORDER BY name")]


def get_company(slug: str):
    init_db()
    with _connect() as db:
        row = db.execute("SELECT * FROM companies WHERE slug=?", (slug,)).fetchone()
        return dict(row) if row else None


def create_company(name: str, sector: str, support_email: str, welcome_message: str = "How can we help today?"):
    init_db()
    slug = slugify(name)[:40].rstrip("-") or "company"
    with _connect() as db:
        base, suffix = slug, 2
        while db.execute("SELECT 1 FROM companies WHERE slug=?", (slug,)).fetchone():
            suffix_text = f"-{suffix}"
            slug = f"{base[:40-len(suffix_text)].rstrip('-')}{suffix_text}"; suffix += 1
        db.execute("INSERT INTO companies VALUES(?,?,?,?,?,?,?)", (name.strip(), slug, sector.strip(), support_email.strip(), welcome_message.strip(), f"faq_{slug.replace('-', '_')}", f"docs_{slug.replace('-', '_')}"))
    return get_company(slug)


def delete_company(company_slug: str):
    """Delete a company, its tickets, and its isolated Chroma collections."""
    company = get_company(company_slug)
    if not company:
        return False
    with _connect() as db:
        db.execute("DELETE FROM escalation_tickets WHERE company_slug=?", (company_slug,))
        db.execute("DELETE FROM companies WHERE slug=?", (company_slug,))
    try:
        import chromadb
        from utils.config import config
        client = chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)
        for collection_name in (company["faq_collection"], company["doc_collection"]):
            try:
                client.delete_collection(collection_name)
            except Exception:
                pass
    except Exception:
        pass
    try:
        from agents.orchestrator import support_orchestrator
        support_orchestrator._answer_cache.clear()
    except Exception:
        pass
    return True


def clear_companies():
    """Delete all registered companies and their isolated collection data."""
    for company in list_companies():
        delete_company(company["slug"])


def create_ticket(ticket_id: str, company_slug: str, user_query: str, reason: str, draft_subject: str, draft_body: str, source: str = "system"):
    init_db()
    with _connect() as db:
        db.execute("INSERT OR REPLACE INTO escalation_tickets(ticket_id,company_slug,user_query,reason,draft_subject,draft_body,status,source) VALUES(?,?,?,?,?,?,COALESCE((SELECT status FROM escalation_tickets WHERE ticket_id=?),'open'),?)",
                   (ticket_id, company_slug, user_query, reason, draft_subject, draft_body, ticket_id, source))


def list_tickets(company_slug: str | None = None, source: str | None = None):
    init_db()
    with _connect() as db:
        clauses, params = ["company_slug IN (SELECT slug FROM companies)"], []
        if company_slug:
            clauses.append("company_slug=?")
            params.append(company_slug)
        if source:
            clauses.append("source=?")
            params.append(source)
        query = "SELECT * FROM escalation_tickets WHERE " + " AND ".join(clauses) + " ORDER BY created_at DESC"
        return [dict(row) for row in db.execute(query, params)]


def delete_ticket(ticket_id: str):
    init_db()
    with _connect() as db:
        db.execute("DELETE FROM escalation_tickets WHERE ticket_id=?", (ticket_id,))


def clear_tickets(company_slug: str | None = None):
    init_db()
    with _connect() as db:
        if company_slug:
            db.execute("DELETE FROM escalation_tickets WHERE company_slug=?", (company_slug,))
        else:
            db.execute("DELETE FROM escalation_tickets")


def update_ticket_status(ticket_id: str, status: str):
    if status not in {"open", "in_progress", "resolved", "closed"}:
        raise ValueError("Invalid ticket status")
    init_db()
    with _connect() as db:
        db.execute("UPDATE escalation_tickets SET status=? WHERE ticket_id=?", (status, ticket_id))


def update_ticket_draft(ticket_id: str, draft_subject: str, draft_body: str):
    """Persist the user's current editable subject and body on their ticket."""
    init_db()
    with _connect() as db:
        db.execute(
            "UPDATE escalation_tickets SET draft_subject=?, draft_body=? WHERE ticket_id=?",
            (draft_subject, draft_body, ticket_id),
        )
