"""Customer-facing Streamlit chat UI for the existing support workflow."""

import base64
import html
import json
import os
import re
import smtplib
from email.message import EmailMessage
import sys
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
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
    :root { --ink:#f4f5f7; --muted:#a7acb8; --line:#363944; --paper:#0d1017; --accent:#ff9800; --panel:#181b23; --sidebar:#262730; }
    .stApp { background:var(--paper); color:var(--ink); font-family:'DM Sans',sans-serif; }
    [data-testid="stChatInput"] textarea,
    [data-testid="stChatInput"] { background:#242631 !important; border-color:#242631 !important; }
    [data-testid="stChatInput"] textarea,
    [data-testid="stChatInput"] input { color:#f4f5f7 !important; caret-color:#ff9800 !important; background:#242631 !important; }
    [data-testid="stChatInput"] textarea::placeholder,
    [data-testid="stChatInput"] input::placeholder { color:#a7acb8 !important; opacity:1 !important; }
    [data-testid="stSidebar"] { background:var(--sidebar); border-right:1px solid #30323c; }
    [data-testid="stSidebar"] > div:first-child { padding:2rem 1.2rem; }
    .brand-mark { display:flex; align-items:center; gap:.65rem; margin-bottom:2rem; font-family:'Manrope',sans-serif; font-weight:800; font-size:1.2rem; }
    .brand-dot { width:2rem; height:2rem; display:grid; place-items:center; color:white; background:var(--accent); border-radius:10px; }
    .page-shell { max-width:900px; margin:0 auto; padding:2rem 1.2rem 1rem; }
    .chat-header { display:flex; align-items:center; justify-content:space-between; border-bottom:1px solid var(--line); padding-bottom:1.1rem; margin-bottom:2rem; }
    .chat-header h1 { margin:0; font-family:'Manrope',sans-serif; font-size:1.35rem; letter-spacing:-.04em; }
    .online { color:#63d297; font-size:.82rem; font-weight:600; }
    .welcome { text-align:center; padding:4.2rem 1rem 2rem; }
    .welcome h2 { font-family:'Manrope',sans-serif; font-size:2.15rem; letter-spacing:-.06em; margin:.5rem 0 .7rem; }
    .welcome p { color:var(--muted); margin:0 auto; max-width:540px; }
    .message-row { display:flex; gap:.8rem; margin:1.3rem 0; align-items:flex-start; }
    .message-row.user { justify-content:flex-end; }
    .avatar { flex:0 0 2rem; height:2rem; border-radius:9px; display:grid; place-items:center; font-size:.78rem; font-weight:700; }
    .avatar.ai { background:var(--accent); color:white; }
    .avatar.user { background:#ff4b4b; color:white; order:2; }
    .bubble { max-width:min(720px,82%); line-height:1.65; padding:.15rem 0; }
    .user .bubble { background:#191c24; border-radius:16px 16px 4px 16px; padding:.75rem 1rem; line-height:1.5; }
    .audio-action { margin-top:.7rem; }
    .history-label { color:#a7acb8; font-size:.72rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; margin:1.6rem 0 .65rem; }
    .history-item { color:#e1e3e8; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; padding:.55rem .7rem; border-radius:9px; font-size:.88rem; }
    .history-item:hover { background:#30323d; }
    .composer-note { text-align:center; color:#858a98; font-size:.72rem; margin-top:.55rem; }
    div[data-testid="stButton"] > button { border-radius:10px; border:1px solid #3b3e49; background:#20232c; color:#f4f5f7; }
    div[data-testid="stButton"] > button:hover { border-color:var(--accent); color:var(--accent); }
    @media (max-width:700px) { .page-shell { padding:1rem .75rem; } .welcome { padding-top:2rem; } .welcome h2 { font-size:1.8rem; } .bubble { max-width:88%; } }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "audio_cache" not in st.session_state:
        st.session_state.audio_cache = {}


def config_setting(name, default):
    return os.getenv(name, default)


def render_admin_portal():
    st.title("Admin Portal")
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


def _update_email_subject(message_index):
    message = st.session_state.messages[message_index]
    draft = message["email_draft"]
    subject_key = f"subj_{message_index}"
    current = st.session_state.get(subject_key, draft.get("base_subject", draft["subject"]))
    current = re.sub(r"^\[(General|Billing|Urgent|Complaint)\]\s*", "", current)
    topic = st.session_state.get(f"topic_{message_index}", "General")
    st.session_state[subject_key] = f"[{topic}] {current or draft.get('base_subject', draft['subject'])}"


def _update_email_body(message_index):
    message = st.session_state.messages[message_index]
    draft = message["email_draft"]
    body_key = f"body_{message_index}"
    base_body = draft.get("base_body", draft["body"])
    current = st.session_state.get(body_key, base_body)
    current = current.split(_DRAFT_DETAILS_MARKER, 1)[0]
    details = []
    contact = st.session_state.get(f"contact_{message_index}", "").strip()
    callback = st.session_state.get(f"callback_{message_index}", "Anytime")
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
        st.session_state.messages = []
        st.rerun()
    st.caption(company["welcome_message"])
    try:
        faq_collection = vector_store.get_collection(company["faq_collection"])
        faq_count = faq_collection.count()
        doc_count = vector_store.get_collection(company["doc_collection"]).count()
        rows = faq_collection.get(include=["metadatas"]) if faq_count else {"metadatas": []}
        questions = list(dict.fromkeys(item.get("question", "") for item in rows.get("metadatas", []) if item.get("question")))[:6]
    except Exception:
        faq_count, doc_count = 0, 0
        questions = []
    if faq_count == 0 and doc_count == 0:
        st.info("No company knowledge base uploaded yet. Sign in to the Admin Portal to add a company and upload its FAQ CSV and policy documents.")
        return
    if faq_count > 0 and questions:
        st.write("Quick starters")
        columns = st.columns(min(3, len(questions)))
        for index, question in enumerate(questions):
            if columns[index % len(columns)].button(question, key=f"quick_{company['slug']}_{index}"):
                submit_query(question)
                st.rerun()
    for index, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_audio_action(index, message["content"], message.get("language", "en"))
                draft = message.get("email_draft")
                if draft:
                    st.markdown("**Support handoff**")
                    draft.setdefault("base_subject", draft.get("subject", ""))
                    draft.setdefault("base_body", draft.get("body", ""))
                    topic_key = f"topic_{index}"
                    subject_key = f"subj_{index}"
                    body_key = f"body_{index}"
                    contact_key = f"contact_{index}"
                    callback_key = f"callback_{index}"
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
                        args=(index,),
                    )
                    to = st.text_input("To", value=draft.get("to", ""), key=f"to_{index}")
                    subject = st.text_input("Subject", key=subject_key)
                    contact_column, callback_column = st.columns(2)
                    with contact_column:
                        st.text_input(
                            "Your contact (phone/email)",
                            key=contact_key,
                            on_change=_update_email_body,
                            args=(index,),
                        )
                    with callback_column:
                        st.selectbox(
                            "Preferred callback window",
                            ["Anytime", "Morning", "Afternoon", "Evening"],
                            key=callback_key,
                            on_change=_update_email_body,
                            args=(index,),
                        )
                    _update_email_body(index)
                    body = st.text_area("Body", key=body_key, height=180)
                    ticket_id = (message.get("debug") or {}).get("ticket_id")
                    if ticket_id:
                        update_ticket_draft(ticket_id, subject, body)
                    draft.update({"to": to, "subject": subject, "body": body})
                    from urllib.parse import quote
                    st.link_button("Open email draft", f"mailto:{quote(to)}?subject={quote(subject)}&body={quote(body)}")
                    if os.getenv("SMTP_HOST") and st.button("Send via SMTP", key=f"smtp_{index}"):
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
          button {{ border:0; background:transparent; color:#ffb74d; cursor:pointer; padding:5px 0; font-size:13px; font-weight:600; }}
          button.playing {{ color:#63d297; }}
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
if "admin_authenticated" not in st.session_state:
    st.session_state.admin_authenticated = False
query_params = st.query_params
incoming_query = query_params.get("chat_query", "") or query_params.get("voice_query", "")
if incoming_query:
    st.query_params.clear()
    submit_query(incoming_query)
    st.rerun()
mode = st.radio("Navigate", ["User Chat Space", "Admin Portal"], horizontal=True, label_visibility="collapsed")
if mode == "Admin Portal":
    render_admin_portal()
else:
    with st.sidebar:
        st.markdown('<div class="brand-mark"><span class="brand-dot">✦</span> AI Support</div>', unsafe_allow_html=True)
        if st.button("＋  New chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.audio_cache = {}
            st.rerun()
        st.markdown('<div class="history-label">Recent conversations</div>', unsafe_allow_html=True)
        user_queries = [message["content"] for message in st.session_state.messages if message["role"] == "user"]
        if user_queries:
            for query in reversed(user_queries[-6:]):
                st.markdown(f'<div class="history-item">{html.escape(query)}</div>', unsafe_allow_html=True)
        else:
            st.caption("Your recent questions will appear here.")
    render_chat()
