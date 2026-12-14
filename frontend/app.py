"""Customer-facing Streamlit chat UI for the existing support workflow."""

import base64
import html
import json
import os
import re
import smtplib
from email.message import EmailMessage
import sys
from uuid import uuid4
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.orchestrator import process_support_query
from utils.speech import transcribe_audio
from utils.text_to_speech import detect_speech_language, synthesize_speech
from utils.tenant_db import (create_company, delete_company, clear_companies,
                             clear_tickets, delete_ticket, get_company,
                             list_companies, list_tickets, update_ticket_status,
                             update_ticket_draft, init_db)
from utils.document_loader import load_faqs_from_bytes, load_policy_documents, chunk_documents
from utils.vectorstore import vector_store
from utils.config import config


st.set_page_config(
    page_title="AI Support",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
      --app-bg:var(--background-color);
      --surface:var(--secondary-background-color);
      --surface-soft:var(--secondary-background-color);
      --ink:var(--text-color);
      --muted:color-mix(in srgb, var(--text-color) 65%, transparent);
      --line:color-mix(in srgb, var(--text-color) 16%, transparent);
      --accent:var(--primary-color, var(--text-color));
      --accent-soft:color-mix(in srgb, var(--primary-color, var(--text-color)) 14%, var(--secondary-background-color));
      --success:var(--primary-color, var(--text-color));
      --shadow:0 10px 28px color-mix(in srgb, var(--text-color) 10%, transparent);
      --user-message:color-mix(in srgb, var(--primary-color, var(--text-color)) 10%, var(--background-color));
      --assistant-message:var(--secondary-background-color);
    }
    .stApp { background:var(--background-color); color:var(--text-color); font-family:Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif; }
    h1,h2,h3 { color:var(--text-color) !important; letter-spacing:-.035em; }
    p, label, [data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"] { color:var(--text-color); }
    [data-testid="stCaptionContainer"] { color:color-mix(in srgb, var(--text-color) 65%, transparent); }
    [data-testid="stSidebar"] { background:var(--secondary-background-color); border-right:1px solid color-mix(in srgb, var(--text-color) 16%, transparent); }
    [data-testid="stSidebar"] > div:first-child { padding:1.35rem 1rem; }
    [data-testid="stChatInput"] textarea,
    [data-testid="stChatInput"] { background:var(--secondary-background-color) !important; border-color:color-mix(in srgb, var(--text-color) 16%, transparent) !important; color:var(--text-color) !important; }
    [data-testid="stChatInput"] textarea::placeholder,
    [data-testid="stTextInput"] input::placeholder,
    [data-testid="stTextArea"] textarea::placeholder { color:color-mix(in srgb, var(--text-color) 65%, transparent) !important; opacity:1 !important; }
    [data-testid="stSelectbox"] label,
    [data-testid="stTextInput"] label,
    [data-testid="stTextArea"] label { color:var(--text-color) !important; font-weight:650; }
    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stSelectbox"] [role="combobox"],
    [data-testid="stSelectbox"] [data-baseweb="select"] span,
    [data-testid="stSelectbox"] [data-baseweb="select"] svg,
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea { background:var(--secondary-background-color) !important; color:var(--text-color) !important; -webkit-text-fill-color:var(--text-color) !important; border-color:color-mix(in srgb, var(--text-color) 16%, transparent) !important; }
    [data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"] { background:var(--secondary-background-color) !important; color:var(--text-color) !important; border-color:color-mix(in srgb, var(--text-color) 16%, transparent) !important; }
    [role="option"], [role="option"] *, [data-baseweb="menu"] li { color:var(--text-color) !important; }
    [role="option"]:hover, [role="option"][aria-selected="true"] { background:color-mix(in srgb, var(--text-color) 12%, var(--secondary-background-color)) !important; }
    [data-testid="stVerticalBlockBorderWrapper"] { border-color:color-mix(in srgb, var(--text-color) 16%, transparent) !important; border-radius:16px !important; box-shadow:var(--shadow); }
    .brand-mark { margin:.1rem 0 .9rem; font-weight:750; font-size:1.12rem; color:var(--text-color); }
    .history-label { color:color-mix(in srgb, var(--text-color) 65%, transparent); font-size:.9rem; font-weight:650; letter-spacing:0; text-transform:none; margin:1.2rem 0 .55rem; }
    .chat-header { display:flex; align-items:center; justify-content:space-between; border-bottom:1px solid var(--line); padding-bottom:1rem; margin-bottom:1.25rem; }
    .chat-header h1 { margin:0; font-size:1.35rem; }
    .workspace-label { color:var(--text-color); font-size:.72rem; font-weight:800; letter-spacing:.1em; text-transform:uppercase; margin:0 0 .45rem; }
    .st-key-workspace_toggle { position:sticky; top:.35rem; z-index:1000; background:var(--secondary-background-color); border:1px solid color-mix(in srgb, var(--text-color) 20%, transparent) !important; border-radius:18px !important; padding:.55rem .85rem; margin-bottom:.85rem; box-shadow:var(--shadow); }
    .st-key-workspace_toggle [data-testid="stRadio"] > div { width:fit-content; gap:.3rem; flex-wrap:nowrap; padding:.24rem; border:1px solid color-mix(in srgb, var(--text-color) 20%, transparent); border-radius:999px; background:var(--secondary-background-color); }
    .st-key-workspace_toggle [data-testid="stRadio"] label { min-height:2.45rem; display:flex; align-items:center; margin:0; padding:.48rem 1rem; border:1px solid color-mix(in srgb, var(--text-color) 20%, transparent); border-radius:999px; background:transparent; color:color-mix(in srgb, var(--text-color) 65%, transparent) !important; white-space:nowrap; }
    .st-key-workspace_toggle [data-testid="stRadio"] label:has(input:checked) { background:var(--primary-color, #6366f1) !important; border-color:var(--primary-color, #6366f1) !important; color:#ffffff !important; box-shadow:0 3px 10px color-mix(in srgb, var(--primary-color, #6366f1) 28%, transparent); }
    .st-key-workspace_toggle [data-testid="stRadio"] label:has(input:checked) * { color:#ffffff !important; }
    .st-key-new_chat_thread button { min-height:2.8rem; border:1px solid color-mix(in srgb, var(--text-color) 20%, transparent) !important; border-radius:12px !important; background:var(--secondary-background-color) !important; color:var(--text-color) !important; box-shadow:0 3px 10px color-mix(in srgb, var(--text-color) 8%, transparent); }
    .st-key-new_chat_thread button:hover { border-color:color-mix(in srgb, var(--primary-color, #6366f1) 65%, transparent) !important; background:color-mix(in srgb, var(--primary-color, #6366f1) 8%, var(--secondary-background-color)) !important; }
    .st-key-quick_starters [data-testid="stHorizontalBlock"] { align-items:stretch; gap:.65rem; }
    .st-key-quick_starters [data-testid="stColumn"] { display:flex; }
    .st-key-quick_starters [data-testid="stColumn"] > div { width:100%; display:flex; }
    .st-key-quick_starters [data-testid="stButton"] { width:100%; height:100%; }
    .st-key-quick_starters [data-testid="stButton"] > button { width:100%; min-height:5.4rem; height:100%; display:flex; justify-content:flex-start; align-items:flex-start; padding:.8rem 1rem !important; text-align:left; white-space:normal; background:var(--secondary-background-color) !important; border:1px solid color-mix(in srgb, var(--text-color) 20%, transparent) !important; border-radius:12px !important; color:var(--text-color) !important; }
    .st-key-quick_starters [data-testid="stButton"] > button p { width:100%; text-align:left; white-space:normal; color:var(--text-color) !important; }
    .st-key-quick_starters [data-testid="stButton"] > button:hover { border-color:color-mix(in srgb, var(--primary-color, #6366f1) 65%, transparent) !important; background:color-mix(in srgb, var(--primary-color, #6366f1) 8%, var(--secondary-background-color)) !important; }
    .st-key-quick_starters div[data-testid="stButton"] > button { background-color:var(--secondary-background-color) !important; border:1px solid color-mix(in srgb, var(--text-color) 22%, transparent) !important; border-radius:12px !important; padding:.85rem 1rem !important; min-height:4.5rem !important; justify-content:flex-start !important; text-align:left !important; }
    .st-key-quick_starters div[data-testid="stButton"] > button:hover { border-color:color-mix(in srgb, var(--primary-color, #6366f1) 65%, transparent) !important; background-color:color-mix(in srgb, var(--primary-color, #6366f1) 8%, var(--secondary-background-color)) !important; }
    [class*="st-key-thread_row_"] [data-testid="stHorizontalBlock"] { gap:.25rem; align-items:center; }
    [class*="st-key-thread_row_"] [data-testid="stButton"] > button { justify-content:flex-start; min-height:2.4rem; padding:.45rem .55rem; text-align:left; background:transparent !important; border-color:transparent !important; box-shadow:none !important; }
    [class*="st-key-thread_row_"] [data-testid="stButton"] > button:hover { background:color-mix(in srgb, var(--text-color) 7%, var(--secondary-background-color)) !important; border-color:color-mix(in srgb, var(--text-color) 12%, transparent) !important; transform:none; }
    [class*="st-key-thread_row_"] [data-testid="stPopover"] > button { min-width:2.3rem; min-height:2.3rem; padding:.2rem !important; border:1px solid transparent !important; border-radius:9px !important; background:transparent !important; color:var(--text-color) !important; box-shadow:none !important; }
    [class*="st-key-thread_row_"] [data-testid="stPopover"] > button:hover { background:color-mix(in srgb, var(--text-color) 8%, var(--secondary-background-color)) !important; border-color:color-mix(in srgb, var(--text-color) 16%, transparent) !important; }
    [data-testid="stSidebar"] .st-key-new_chat_thread button { width:100%; min-height:2.8rem; border:1px solid color-mix(in srgb, var(--text-color) 20%, transparent) !important; border-radius:11px !important; background:var(--secondary-background-color) !important; color:var(--text-color) !important; box-shadow:none !important; }
    [data-testid="stSidebar"] .st-key-new_chat_thread button:hover { border-color:color-mix(in srgb, var(--text-color) 30%, transparent) !important; background:color-mix(in srgb, var(--text-color) 5%, var(--secondary-background-color)) !important; transform:none; }
    .online { color:var(--success); font-size:.8rem; font-weight:700; }
    .company-banner { display:flex; align-items:center; justify-content:space-between; gap:1rem; flex-wrap:wrap; padding:1rem 1.15rem; margin:.5rem 0 1.25rem; background:var(--secondary-background-color); color:var(--text-color); border:1px solid color-mix(in srgb, var(--text-color) 16%, transparent); border-radius:16px; box-shadow:var(--shadow); }
    .company-title { font-size:1.08rem; font-weight:800; color:var(--text-color); }
    .company-subtitle { color:color-mix(in srgb, var(--text-color) 65%, transparent); font-size:.84rem; margin-top:.15rem; }
    .pill { display:inline-flex; align-items:center; border:1px solid color-mix(in srgb, var(--text-color) 16%, transparent); border-radius:999px; padding:.28rem .7rem; background:var(--secondary-background-color); color:var(--text-color); font-size:.75rem; font-weight:700; white-space:nowrap; }
    .pill.ready { color:var(--primary-color, var(--text-color)); }
    .welcome { text-align:center; padding:2.4rem 1rem 1.2rem; }
    .welcome h2 { font-size:2rem; margin:.7rem 0 .45rem; }
    .welcome p { color:color-mix(in srgb, var(--text-color) 65%, transparent); margin:0 auto; max-width:540px; }
    [data-testid="stChatMessage"] { border:1px solid color-mix(in srgb, var(--text-color) 16%, transparent); border-radius:16px; padding:.85rem 1rem; margin:.75rem 0; box-shadow:var(--shadow); }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) { background:var(--user-message); }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) { background:var(--assistant-message); }
    .agent-badge { display:inline-flex; padding:.18rem .58rem; border-radius:999px; margin:0 0 .45rem; font-size:.68rem; font-weight:800; letter-spacing:.04em; text-transform:uppercase; background:var(--accent-soft); color:var(--accent); }
    .agent-badge.escalation { background:color-mix(in srgb, var(--primary-color, var(--text-color)) 18%, var(--secondary-background-color)); color:var(--text-color); border:1px solid color-mix(in srgb, var(--text-color) 16%, transparent); }
    .history-label + div[data-testid="stHorizontalBlock"] { gap:.35rem; }
    div[data-testid="stButton"] > button,
    [data-testid="stSidebar"] div[data-testid="stButton"] > button,
    [data-testid="stMain"] div[data-testid="stButton"] > button,
    div[data-testid="stFormSubmitButton"] > button,
    div[data-testid="stLinkButton"] > a { border-radius:12px; border:1px solid color-mix(in srgb, var(--text-color) 16%, transparent) !important; background:var(--secondary-background-color) !important; color:var(--text-color) !important; font-weight:650; transition:all .15s ease; }
    [data-testid="stBaseButton-primary"],
    button[data-testid="stBaseButton-primary"] { background:var(--primary-color) !important; color:var(--text-color) !important; border-color:var(--primary-color) !important; }
    [data-testid="stSidebar"] .st-key-new_chat_thread [data-testid="stBaseButton-primary"],
    [data-testid="stSidebar"] .st-key-new_chat_thread button { min-height:2.8rem; border:1px solid color-mix(in srgb, var(--text-color) 20%, transparent) !important; border-radius:11px !important; background:var(--secondary-background-color) !important; color:var(--text-color) !important; box-shadow:none !important; }
    div[data-testid="stButton"] > button:hover,
    div[data-testid="stFormSubmitButton"] > button:hover,
    div[data-testid="stLinkButton"] > a:hover { border-color:var(--accent); color:var(--accent); transform:translateY(-1px); }
    div[data-testid="stRadio"] > div { gap:.4rem; flex-wrap:wrap; }
    div[data-testid="stRadio"] label { border:1px solid color-mix(in srgb, var(--text-color) 16%, transparent); border-radius:999px; background:var(--secondary-background-color); padding:.32rem .8rem; color:var(--text-color) !important; }
    div[data-testid="stRadio"] label:has(input:checked) { background:color-mix(in srgb, var(--primary-color, var(--text-color)) 16%, var(--secondary-background-color)); border-color:var(--primary-color, var(--text-color)); color:var(--text-color) !important; }
    div[data-testid="stRadio"] input { accent-color:var(--primary-color, var(--text-color)); }
    [data-testid="stTabs"] [role="tab"] { border-radius:10px 10px 0 0; padding:.65rem 1rem; }
    [data-testid="stTabs"] [role="tab"], [data-testid="stTabs"] [role="tab"] p { color:var(--text-color) !important; }
    [data-testid="stForm"] { background:var(--secondary-background-color); border:1px solid color-mix(in srgb, var(--text-color) 16%, transparent); border-radius:16px; padding:1rem; }
    [data-testid="stExpander"] { border-color:var(--line); border-radius:12px; }
    .draft-heading { font-size:.96rem; font-weight:800; margin:.1rem 0 .65rem; }
    @media (max-width:760px) {
      [data-testid="stSidebar"] > div:first-child { padding:1rem .7rem; }
      .company-banner { align-items:flex-start; }
      [data-testid="stChatMessage"] { padding:.65rem .7rem; }
      .welcome { padding-top:1.25rem; }
      .welcome h2 { font-size:1.65rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "audio_cache" not in st.session_state:
        st.session_state.audio_cache = {}
    if "chat_threads" not in st.session_state:
        st.session_state.chat_threads = {}
    if "active_thread_ids" not in st.session_state:
        st.session_state.active_thread_ids = {}


def _threads_for(company_slug: str):
    return st.session_state.chat_threads.setdefault(company_slug, [])


def _new_chat_thread(company_slug: str, messages=None):
    _threads_for(company_slug)[:] = [
        thread for thread in _threads_for(company_slug)
        if thread.get("saved") or thread.get("messages")
    ]
    thread = {
        "id": uuid4().hex,
        "title": "New conversation",
        "messages": messages if messages is not None else [],
        "saved": bool(messages),
    }
    _threads_for(company_slug).insert(0, thread)
    st.session_state.active_thread_ids[company_slug] = thread["id"]
    if st.session_state.get("company_slug") == company_slug:
        st.session_state.messages = thread["messages"]
        st.session_state.audio_cache = {}
    return thread


def _ensure_active_thread(company_slug: str):
    threads = _threads_for(company_slug)
    active_id = st.session_state.active_thread_ids.get(company_slug)
    active = next((thread for thread in threads if thread["id"] == active_id), None)
    if active is None:
        legacy_messages = st.session_state.messages if not threads else []
        active = _new_chat_thread(company_slug, legacy_messages)
    if st.session_state.get("company_slug") == company_slug:
        st.session_state.messages = active["messages"]
    return active


def _activate_chat_thread(company_slug: str, thread_id: str):
    thread = next((item for item in _threads_for(company_slug) if item["id"] == thread_id), None)
    if thread is None:
        return
    st.session_state.active_thread_ids[company_slug] = thread_id
    _threads_for(company_slug).remove(thread)
    _threads_for(company_slug).insert(0, thread)
    st.session_state.company_slug = company_slug
    st.session_state.messages = thread["messages"]
    st.session_state.audio_cache = {}


def _delete_chat_thread(company_slug: str, thread_id: str):
    threads = _threads_for(company_slug)
    was_active = st.session_state.active_thread_ids.get(company_slug) == thread_id
    prefix = f"draft_{thread_id}_"
    for key in [key for key in list(st.session_state.keys()) if str(key).startswith(prefix)]:
        del st.session_state[key]
    threads[:] = [thread for thread in threads if thread["id"] != thread_id]
    if was_active:
        st.session_state.active_thread_ids.pop(company_slug, None)
        if st.session_state.get("company_slug") == company_slug:
            st.session_state.messages = []
            st.session_state.audio_cache = {}
        _ensure_active_thread(company_slug)


def _clear_company_chats(company_slug: str):
    _threads_for(company_slug).clear()
    st.session_state.active_thread_ids.pop(company_slug, None)
    if st.session_state.get("company_slug") == company_slug:
        st.session_state.messages = []
        st.session_state.audio_cache = {}
    _new_chat_thread(company_slug)


def _chat_title(thread: dict) -> str:
    first_user_message = next(
        (item.get("content", "") for item in thread["messages"] if item.get("role") == "user"),
        "New conversation",
    )
    return first_user_message.replace("\n", " ")[:42] + ("…" if len(first_user_message) > 42 else "")


def config_setting(name, default):
    return os.getenv(name, default)


def render_admin_portal():
    st.markdown(
        '<div class="company-banner"><div><div class="company-title">Admin Portal</div>'
        '<div class="company-subtitle">Manage company knowledge bases and customer handoffs.</div></div>'
        '<span class="pill">Workspace</span></div>',
        unsafe_allow_html=True,
    )
    if not st.session_state.get("admin_authenticated"):
        with st.form("admin_login"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in")
        if submitted:
            if username == config_setting("ADMIN_USERNAME", "admin") and password == config_setting("ADMIN_PASSWORD", "admin123"):
                st.session_state.admin_authenticated = True
                st.rerun()
            st.error("Invalid username or password.")
        return
    if st.button("Sign out", key="admin_logout"):
        st.session_state.admin_authenticated = False
        st.rerun()

    company_tab, ticket_tab = st.tabs(["Companies", "Escalation tickets"])
    with company_tab:
        st.subheader("Create a company")
        with st.form("new_company"):
            name = st.text_input("Company name")
            sector = st.text_input("Industry / sector")
            email = st.text_input("Escalation support email")
            welcome = st.text_input("Welcome message", value="How can we help today?")
            create = st.form_submit_button("Create company")
        if create:
            if not name.strip() or not sector.strip() or not email.strip():
                st.error("Name, sector, and support email are required.")
            else:
                company = create_company(name, sector, email, welcome)
                st.success(f"Created {company['name']} ({company['slug']}).")
        companies = list_companies()
        if companies:
            company = st.selectbox("Company to manage", companies, format_func=lambda item: f"{item['name']} · {item['sector']}")
            st.caption(f"Isolated collections: {company['faq_collection']} and {company['doc_collection']}")
            faq_file = st.file_uploader("FAQ CSV (question and answer columns)", type=["csv"], key="faq_upload")
            policy_files = st.file_uploader("Policy PDF/TXT files", type=["pdf", "txt"], accept_multiple_files=True, key="policy_upload")
            if st.button("Index uploaded knowledge", key="index_tenant"):
                try:
                    if faq_file:
                        vector_store.index_faqs(load_faqs_from_bytes(faq_file.getvalue()), True, company["faq_collection"])
                    if policy_files:
                        folder = Path(config.CHROMA_PERSIST_DIR).parent.parent / "data" / "companies" / company["slug"]
                        folder.mkdir(parents=True, exist_ok=True)
                        for uploaded in policy_files:
                            filename = re.sub(r"[^A-Za-z0-9._-]", "_", Path(uploaded.name).name)
                            (folder / filename).write_bytes(uploaded.getvalue())
                        documents = load_policy_documents(str(folder))
                        chunks = chunk_documents(documents, chunk_size=500, chunk_overlap=50)
                        vector_store.index_documents(chunks, True, company["doc_collection"])
                    from agents.orchestrator import support_orchestrator
                    support_orchestrator._answer_cache.clear()
                    st.success("Knowledge indexed into isolated collections.")
                except Exception as error:
                    st.error(f"Could not index uploads: {error}")
            if st.button("Delete selected company", key="delete_company"):
                delete_company(company["slug"])
                st.success(f"Deleted {company['name']} and its indexed collections.")
                st.rerun()
            if st.button("Clear all companies", key="clear_companies"):
                clear_companies()
                st.rerun()
        else:
            st.info("No companies have been created yet.")
    with ticket_tab:
        tickets = list_tickets(source="user_chat")
        if tickets and st.button("Clear all user chat tickets", key="clear_tickets"):
            clear_tickets()
            st.rerun()
        for ticket in tickets:
            with st.expander(f"{ticket['ticket_id']} · {ticket['company_slug']} · {ticket['status']}"):
                st.write(ticket["user_query"])
                st.caption(ticket["reason"])
                statuses = ["open", "in_progress", "resolved", "closed"]
                status = st.selectbox("Status", statuses, index=statuses.index(ticket["status"]), key=f"status_{ticket['ticket_id']}")
                if st.button("Update status", key=f"update_{ticket['ticket_id']}"):
                    update_ticket_status(ticket["ticket_id"], status)
                    st.rerun()
                st.text_input("Draft subject", value=ticket["draft_subject"], key=f"subject_{ticket['ticket_id']}")
                st.text_area("Draft body", value=ticket["draft_body"], key=f"body_{ticket['ticket_id']}")
                if st.button("Delete ticket", key=f"delete_{ticket['ticket_id']}"):
                    delete_ticket(ticket["ticket_id"])
                    st.rerun()
        if not tickets:
            st.info("No escalation tickets from user chats.")


def send_smtp(to_address, subject, body):
    host = os.getenv("SMTP_HOST", "")
    if not host:
        raise ValueError("SMTP_HOST is not configured")
    message = EmailMessage()
    message["From"] = os.getenv("SMTP_FROM", os.getenv("SMTP_USERNAME", ""))
    message["To"], message["Subject"] = to_address, subject
    message.set_content(body)
    with smtplib.SMTP(host, int(os.getenv("SMTP_PORT", "587")), timeout=10) as server:
        server.starttls()
        if os.getenv("SMTP_USERNAME"):
            server.login(os.getenv("SMTP_USERNAME"), os.getenv("SMTP_PASSWORD", ""))
        server.send_message(message)


_DRAFT_DETAILS_MARKER = "\n\nCustomer contact and callback details:\n"


def _update_email_subject(message_index, thread_id):
    message = st.session_state.messages[message_index]
    draft = message["email_draft"]
    subject_key = f"draft_{thread_id}_{message_index}_subject"
    current = st.session_state.get(subject_key, draft.get("base_subject", draft["subject"]))
    current = re.sub(r"^\[(General|Billing|Urgent|Complaint)\]\s*", "", current)
    topic = st.session_state.get(f"draft_{thread_id}_{message_index}_topic", "General")
    st.session_state[subject_key] = f"[{topic}] {current or draft.get('base_subject', draft['subject'])}"


def _update_email_body(message_index, thread_id):
    message = st.session_state.messages[message_index]
    draft = message["email_draft"]
    body_key = f"draft_{thread_id}_{message_index}_body"
    base_body = draft.get("base_body", draft["body"])
    current = st.session_state.get(body_key, base_body)
    current = current.split(_DRAFT_DETAILS_MARKER, 1)[0]
    details = []
    contact = st.session_state.get(f"draft_{thread_id}_{message_index}_contact", "").strip()
    callback = st.session_state.get(f"draft_{thread_id}_{message_index}_callback", "Anytime")
    if contact:
        details.append(f"Your contact: {contact}")
    if callback:
        details.append(f"Preferred callback window: {callback}")
    st.session_state[body_key] = current + _DRAFT_DETAILS_MARKER + "\n".join(details)


def render_chat():
    st.title("User Chat Space")
    companies = list_companies()
    if not companies:
        st.info("No company knowledge base uploaded yet. Sign in to the Admin Portal to add a company and upload its FAQ CSV and policy documents.")
        return
    labels = [f"{item['name']} · {item['sector']}" for item in companies]
    current = next((i for i, item in enumerate(companies) if item["slug"] == st.session_state.company_slug), 0)
    company = companies[st.selectbox("Get support for", range(len(companies)), index=current, format_func=lambda index: labels[index])]
    if company["slug"] != st.session_state.company_slug:
        st.session_state.company_slug = company["slug"]
        _ensure_active_thread(company["slug"])
        st.session_state.audio_cache = {}
        st.rerun()
    try:
        faq_collection = vector_store.get_collection(company["faq_collection"])
        faq_count = faq_collection.count()
        doc_count = vector_store.get_collection(company["doc_collection"]).count()
        rows = faq_collection.get(include=["metadatas"]) if faq_count else {"metadatas": []}
        questions = list(dict.fromkeys(item.get("question", "") for item in rows.get("metadatas", []) if item.get("question")))[:6]
    except Exception:
        faq_count, doc_count = 0, 0
        questions = []
    indexed_status = f"{faq_count} FAQs · {doc_count} policy chunks indexed"
    status_class = "ready" if faq_count or doc_count else ""
    st.markdown(
        f'<div class="company-banner"><div><div class="company-title">{html.escape(company["name"])}</div>'
        f'<div class="company-subtitle">{html.escape(company["welcome_message"])}</div></div>'
        f'<div style="display:flex;gap:.45rem;flex-wrap:wrap"><span class="pill">{html.escape(company["sector"])}</span>'
        f'<span class="pill {status_class}">{html.escape(indexed_status)}</span></div></div>',
        unsafe_allow_html=True,
    )
    if faq_count == 0 and doc_count == 0:
        st.info("No company knowledge base uploaded yet. Sign in to the Admin Portal to add a company and upload its FAQ CSV and policy documents.")
        return
    if not st.session_state.messages:
        st.markdown(
            '<div class="welcome"><h2>How can we help?</h2>'
            '<p>Choose a quick starter or ask a question. Answers are grounded in this company\'s support content.</p></div>',
            unsafe_allow_html=True,
        )
    if faq_count > 0 and questions:
        st.write("Quick starters")
        with st.container(key="quick_starters"):
            columns = st.columns(min(3, len(questions)))
            for index, question in enumerate(questions):
                if columns[index % len(columns)].button(question, key=f"quick_{company['slug']}_{index}"):
                    submit_query(question)
                    st.rerun()
    active_thread_id = st.session_state.active_thread_ids.get(company["slug"], "active")
    for index, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                agent_name = (message.get("debug") or {}).get("agent") or (message.get("debug") or {}).get("route", "support")
                agent_name = str(agent_name).lower()
                agent_label = {"faq": "FAQ", "rag": "RAG", "escalation": "Escalation"}.get(agent_name, "Support")
                st.markdown(
                    f'<span class="agent-badge {agent_name if agent_name in ("faq", "rag", "escalation") else ""}">{agent_label}</span>',
                    unsafe_allow_html=True,
                )
                render_audio_action(index, message["content"], message.get("language", "en"))
                draft = message.get("email_draft")
                if draft:
                    with st.container(border=True):
                        st.markdown('<div class="draft-heading">Email the support team</div>', unsafe_allow_html=True)
                        draft.setdefault("base_subject", draft.get("subject", ""))
                        draft.setdefault("base_body", draft.get("body", ""))
                        topic_key = f"draft_{active_thread_id}_{index}_topic"
                        subject_key = f"draft_{active_thread_id}_{index}_subject"
                        body_key = f"draft_{active_thread_id}_{index}_body"
                        contact_key = f"draft_{active_thread_id}_{index}_contact"
                        callback_key = f"draft_{active_thread_id}_{index}_callback"
                        to_key = f"draft_{active_thread_id}_{index}_to"
                        st.session_state.setdefault(topic_key, "General")
                        st.session_state.setdefault(subject_key, f"[General] {draft['base_subject']}")
                        st.session_state.setdefault(body_key, draft["base_body"])
                        st.session_state.setdefault(contact_key, "")
                        st.session_state.setdefault(callback_key, "Anytime")
                        st.caption("Topic")
                        st.radio(
                            "Topic",
                            ["General", "Billing", "Urgent", "Complaint"],
                            horizontal=True,
                            label_visibility="collapsed",
                            key=topic_key,
                            on_change=_update_email_subject,
                            args=(index, active_thread_id),
                        )
                        to = st.text_input("To", value=draft.get("to", ""), key=to_key)
                        subject = st.text_input("Subject", key=subject_key)
                        contact_column, callback_column = st.columns(2)
                        with contact_column:
                            st.text_input(
                                "Your contact (phone/email)",
                                key=contact_key,
                                on_change=_update_email_body,
                                args=(index, active_thread_id),
                            )
                        with callback_column:
                            st.selectbox(
                                "Preferred callback window",
                                ["Anytime", "Morning", "Afternoon", "Evening"],
                                key=callback_key,
                                on_change=_update_email_body,
                                args=(index, active_thread_id),
                            )
                        _update_email_body(index, active_thread_id)
                        body = st.text_area("Body", key=body_key, height=180)
                        ticket_id = (message.get("debug") or {}).get("ticket_id")
                        if ticket_id:
                            update_ticket_draft(ticket_id, subject, body)
                        draft.update({"to": to, "subject": subject, "body": body})
                        from urllib.parse import quote
                        action_column, smtp_column = st.columns(2)
                        with action_column:
                            st.link_button("Open email draft", f"mailto:{quote(to)}?subject={quote(subject)}&body={quote(body)}", use_container_width=True)
                        with smtp_column:
                            if os.getenv("SMTP_HOST") and st.button("Send via SMTP", key=f"smtp_{index}", use_container_width=True):
                                try:
                                    send_smtp(to, subject, body)
                                    st.success("Email sent.")
                                except Exception as error:
                                    st.error(f"SMTP send failed: {error}")
                if message.get("debug"):
                    with st.expander("Debug Details"):
                        st.json(message["debug"])
    submitted = st.chat_input("Ask about this company’s products, policies, or support...", accept_audio=True, audio_sample_rate=16000)
    if submitted:
        try:
            query = transcribe_audio(submitted.audio) if hasattr(submitted, "audio") and submitted.audio is not None else (submitted.text if hasattr(submitted, "text") else str(submitted))
        except Exception as error:
            st.error(f"Voice typing failed: {error}")
            return
        if query.strip():
            submit_query(query)
            st.rerun()
def submit_query(query: str) -> None:
    clean_query = (query or "").strip()
    if not clean_query:
        return
    st.session_state.messages.append({"role": "user", "content": clean_query})
    company = get_company(st.session_state.get("company_slug", ""))
    if not company:
        return
    active_thread = _ensure_active_thread(company["slug"])
    st.session_state.messages = active_thread["messages"]
    company["ticket_source"] = "user_chat"
    company["recent_user_messages"] = [
        item["content"]
        for item in st.session_state.messages
        if item.get("role") == "user"
    ][-5:]
    response = process_support_query(clean_query, company=company)
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response["answer"],
            "language": detect_speech_language(clean_query),
            "debug": {
                "agent": response.get("agent"),
                "route": response.get("route"),
                "confidence": response.get("confidence"),
                "reason": response.get("reason"),
                "sources": response.get("sources", []),
                "faq_candidate": response.get("debug"),
                "ticket_id": response.get("ticket_id"),
                "guardrail_passed": response.get("guardrail_passed"),
                "trace": response.get("trace", []),
            },
            "email_draft": response.get("email_draft"),
        }
    )
    active_thread["title"] = _chat_title(active_thread)
    active_thread["saved"] = True
    threads = _threads_for(company["slug"])
    threads.remove(active_thread)
    threads.insert(0, active_thread)


def render_audio_action(message_index: int, text: str, language: str = "en") -> None:
    audio_bytes = b""
    if message_index not in st.session_state.audio_cache:
        try:
            st.session_state.audio_cache[message_index] = synthesize_speech(text, language)
        except Exception:
            st.session_state.audio_cache[message_index] = b""

    audio_bytes = st.session_state.audio_cache[message_index]
    encoded_audio = base64.b64encode(audio_bytes).decode("ascii") if audio_bytes else ""
    quoted_text = json.dumps(text)
    components.html(
        f"""
        <style>
          body {{ margin:0; background:transparent; font-family:'DM Sans',sans-serif; }}
          button {{ border:0; background:transparent; color:CanvasText; cursor:pointer; padding:5px 0; font-size:13px; font-weight:600; }}
          button.playing {{ color:Highlight; }}
        </style>
        <button id="audioButton" type="button">🔊 Hear response</button>
        <button id="stopButton" type="button" class="stop">■ Stop audio</button>
        <script>
          const button = document.getElementById('audioButton');
          const stopButton = document.getElementById('stopButton');
          const responseText = {quoted_text};
          const responseLanguage = {json.dumps({"en": "en-US", "ta": "ta-IN", "hi": "hi-IN", "ar": "ar-SA", "zh-CN": "zh-CN"}.get(language, "en-US"))};
          const audio = {f"new Audio('data:audio/mpeg;base64,{encoded_audio}')" if encoded_audio else "null"};
          const resetControls = () => {{
            button.disabled = false;
            button.className = '';
            button.textContent = '🔊 Hear response';
          }};
          const speakWithBrowser = () => {{
            if (!('speechSynthesis' in window)) {{
              button.textContent = '⚠️ Audio unavailable';
              return;
            }}
            window.speechSynthesis.cancel();
            const utterance = new SpeechSynthesisUtterance(responseText);
            utterance.lang = responseLanguage;
            utterance.onend = resetControls;
            utterance.onerror = resetControls;
            window.speechSynthesis.speak(utterance);
            button.textContent = '🔊 Playing...';
          }};
          stopButton.onclick = () => {{
            if (audio) audio.pause();
            if ('speechSynthesis' in window) window.speechSynthesis.cancel();
            resetControls();
          }};
          button.onclick = async () => {{
            button.disabled = true;
            button.className = 'playing';
            button.textContent = '⏳ Preparing audio...';
            try {{
              if (!audio) {{
                speakWithBrowser();
                return;
              }}
              await audio.play();
              button.textContent = '🔊 Playing...';
            }} catch (error) {{
              speakWithBrowser();
            }}
          }};
          if (audio) {{
            audio.onended = resetControls;
            audio.onerror = speakWithBrowser;
          }}
        </script>
        """,
        height=40,
        scrolling=False,
    )


def render_composer() -> None:
    submitted = st.chat_input(
        "Ask about orders, refunds, shipping...",
        accept_audio=True,
        audio_sample_rate=16000,
    )
    if submitted:
        if hasattr(submitted, "audio") and submitted.audio is not None:
            try:
                query = transcribe_audio(submitted.audio)
            except Exception as error:
                st.error(f"Voice typing failed: {error}")
                return
        else:
            query = submitted.text if hasattr(submitted, "text") else str(submitted)
        if query.strip():
            submit_query(query)
            st.rerun()
        else:
            st.warning("No speech was detected. Please try recording again.")


init_state()
init_db()
if "company_slug" not in st.session_state:
    st.session_state.company_slug = "default"
_ensure_active_thread(st.session_state.company_slug)
if "admin_authenticated" not in st.session_state:
    st.session_state.admin_authenticated = False
query_params = st.query_params
incoming_query = query_params.get("chat_query", "") or query_params.get("voice_query", "")
if incoming_query:
    st.query_params.clear()
    submit_query(incoming_query)
    st.rerun()
with st.container(key="workspace_toggle", border=True):
    st.markdown('<div class="workspace-label">Workspace</div>', unsafe_allow_html=True)
    mode = st.radio("Navigate", ["User Chat Space", "Admin Portal"], horizontal=True, label_visibility="collapsed")
if mode == "Admin Portal":
    render_admin_portal()
else:
    with st.sidebar:
        st.markdown('<div class="brand-mark">AI Support</div>', unsafe_allow_html=True)
        active_company_slug = st.session_state.company_slug
        if st.button("＋  New chat", type="primary", use_container_width=True, key="new_chat_thread"):
            _new_chat_thread(active_company_slug)
            st.rerun()
        st.markdown('<div class="history-label">Chats</div>', unsafe_allow_html=True)
        recent_threads = [thread for thread in _threads_for(active_company_slug) if thread.get("saved")]
        active_thread_id = st.session_state.active_thread_ids.get(active_company_slug)
        if recent_threads:
            for thread in recent_threads[:20]:
                title = _chat_title(thread)
                with st.container(key=f"thread_row_{thread['id']}"):
                    open_column, menu_column = st.columns([.84, .16], gap="small", vertical_alignment="center")
                    with open_column:
                        if st.button(
                            title,
                            key=f"open_thread_{thread['id']}",
                            type="primary" if thread["id"] == active_thread_id else "secondary",
                            use_container_width=True,
                        ):
                            _activate_chat_thread(active_company_slug, thread["id"])
                            st.rerun()
                    with menu_column:
                        with st.popover("⋮", help="Conversation options", use_container_width=True):
                            if st.button("Delete", key=f"delete_thread_{thread['id']}", use_container_width=True):
                                _delete_chat_thread(active_company_slug, thread["id"])
                                st.rerun()
            if st.button("Clear all chats", use_container_width=True, key="clear_company_chats"):
                _clear_company_chats(active_company_slug)
                st.rerun()
        else:
            st.caption("No saved conversations yet.")
    render_chat()
