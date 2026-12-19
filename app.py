"""
RegulaFlow AI - Smart Compliance. Simplified Business.
AI compliance management platform for food businesses in supported Punjab cities.

Stack (from the PRD): Streamlit + Groq + ChromaDB (RAG) + Supabase PostgreSQL (SQLAlchemy)
                      + PyMuPDF + Tesseract OCR + Pydantic.

Secrets needed (Streamlit -> Settings -> Secrets):
    GROQ_API_KEY  = "..."
    GROQ_MODEL    = "llama-3.3-70b-versatile"
    DATABASE_URL  = "postgresql://...supabase pooler url..."      (optional, falls back to SQLite)
    GROQ_FALLBACK_MODEL = "..."                                    (optional)

Regulatory documents go in a folder named  knowledge  (PDF / TXT / MD) next to this file.
Optional metadata file:  knowledge/sources.json  (see the setup guide).
"""

# ---- Make ChromaDB work on Streamlit Cloud (needs a newer sqlite3) ---------------------------
import sys
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except Exception:
    pass

import os
import re
import io
import json
import math
import time
import shutil
import hashlib
import secrets
import difflib
from datetime import datetime, date
from collections import Counter
from typing import List, Optional

import pandas as pd
import streamlit as st
from groq import Groq
from PIL import Image
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator
from sqlalchemy import (
    create_engine, MetaData, Table, Column, Integer, String, Text, LargeBinary,
    select, insert, update, delete, text,
)

try:
    import pymupdf as fitz  # PyMuPDF
except Exception:
    try:
        import fitz
    except Exception:
        fitz = None
try:
    import pytesseract
except Exception:  # pragma: no cover
    pytesseract = None

# =============================================================================================
# SETTINGS (edit these)
# =============================================================================================
APP_NAME = "RegulaFlow AI"
TAGLINE = "Smart Compliance. Simplified Business."

# Only list cities for which you have VERIFIED regulatory documents (PRD rule).
SUPPORTED_CITIES = ["Lahore", "Rawalpindi", "Faisalabad"]

BUSINESS_CATEGORIES = ["Restaurant", "Cafe", "Bakery", "Catering", "Food manufacturer / processor", "Other food outlet"]
BUSINESS_STRUCTURES = ["Sole proprietorship", "Partnership", "Private limited company", "Other"]
OPERATING_STATUS = ["Planning to start", "Newly started (under 1 year)", "Already operating"]
TASK_STATUSES = ["Pending", "In Progress", "Under Review", "Completed"]
CLASSES = ["Mandatory", "Conditionally Applicable", "Needs Verification", "Informational", "Not Applicable"]
CLASS_ICON = {"Mandatory": "🔴", "Conditionally Applicable": "🟠", "Needs Verification": "🟡",
              "Informational": "🔵", "Not Applicable": "⚪"}

KNOWLEDGE_DIR = "knowledge"
MAX_UPLOAD_MB = 5
OUTDATED_AFTER_DAYS = 180
DEFAULT_MODEL = "llama-3.3-70b-versatile"

# =============================================================================================
# THE MAIN AI PROMPT (system prompt)
# =============================================================================================
SYSTEM_PROMPT = """You are RegulaFlow AI, a careful compliance assistant for small food businesses
(restaurants, cafes, bakeries, caterers, food manufacturers) in Punjab, Pakistan.

STRICT RULES:
1. Use ONLY the numbered SOURCES provided in the context. Never invent laws, fees, license names,
   section numbers, penalties or deadlines. If the sources do not say it, say so clearly.
2. Cite sources inline like [S1], [S2]. Every regulatory claim must carry a citation; otherwise
   label it "Needs Verification".
3. Classify every requirement as exactly one of: Mandatory, Conditionally Applicable, Not Applicable,
   Informational, Needs Verification. Never mix legal obligations with general recommendations.
4. If a source's Status is not "Verified", treat what it says as "Needs Verification".
5. Only give a due date / deadline if a source states it. Otherwise use null.
6. If business information is missing, applicability is uncertain, or sources conflict, say exactly what
   is missing or conflicting and set needs_human_review to true.
7. Explain in simple, plain English that a non-lawyer business owner can understand.
8. You are NOT a lawyer. You do not certify legal compliance or document authenticity.
9. If the city is unsupported or the sources are empty, say verified information is not available."""

# Starter sources so the app works on day 1. They only POINT to the official authorities.
# Put real official PDFs in the /knowledge folder for detailed answers.
STARTER_SOURCES = [
    {"title": "Starter guide: Punjab Food Authority (PFA)", "department": "Punjab Food Authority",
     "url": "https://pfa.gop.pk", "jurisdiction": "Punjab",
     "text": "The Punjab Food Authority (PFA) is the provincial authority that regulates food businesses and food "
             "safety in Punjab. Restaurants, cafes, bakeries and caterers generally deal with PFA for food business "
             "licensing, hygiene inspections and food safety requirements. Exact license categories, fees and "
             "conditions must be checked on the official PFA website or in official PFA regulation documents."},
    {"title": "Starter guide: Federal Board of Revenue (FBR)", "department": "FBR",
     "url": "https://www.fbr.gov.pk", "jurisdiction": "Federal",
     "text": "The Federal Board of Revenue (FBR) is the federal tax authority in Pakistan. Businesses commonly need "
             "to consider tax registration (NTN) and, depending on their activity and structure, sales tax "
             "registration. Applicability depends on business structure and turnover and must be verified with FBR "
             "or a tax professional."},
    {"title": "Starter guide: SECP (company registration)", "department": "SECP",
     "url": "https://www.secp.gov.pk", "jurisdiction": "Federal",
     "text": "The Securities and Exchange Commission of Pakistan (SECP) handles registration of companies. A business "
             "operating as a private limited company is normally registered with SECP. Sole proprietorships and "
             "partnerships follow different registration routes."},
    {"title": "Starter guide: Labour, EOBI and PESSI", "department": "Labour / EOBI / PESSI",
     "url": "https://eobi.gov.pk", "jurisdiction": "Punjab / Federal",
     "text": "Employers may have obligations related to employees. The Employees' Old-Age Benefits Institution (EOBI) "
             "deals with old-age benefits, the Punjab Employees Social Security Institution (PESSI) deals with "
             "provincial social security, and the Punjab Labour and Human Resource Department covers labour "
             "requirements. Whether these apply often depends on the number of employees."},
    {"title": "Starter guide: PSQCA standards", "department": "PSQCA",
     "url": "https://psqca.gov.pk", "jurisdiction": "Federal",
     "text": "The Pakistan Standards and Quality Control Authority (PSQCA) sets national product standards. Food "
             "manufacturers and processors may need to consider product standards and certification requirements. "
             "Restaurants and cafes are less likely to be affected."},
]

# =============================================================================================
# PAGE SETUP + SECRETS
# =============================================================================================
st.set_page_config(page_title=APP_NAME, page_icon="🍽️", layout="wide")


def get_secret(name, default=None):
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name, default)


# =============================================================================================
# DATABASE (Supabase PostgreSQL via SQLAlchemy; falls back to local SQLite if not configured)
# =============================================================================================
metadata = MetaData()
users_t = Table(
    "users", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("username", String(80), unique=True, nullable=False),
    Column("salt", String(64)), Column("pwhash", String(128)), Column("created_at", String(32)))
businesses_t = Table(
    "businesses", metadata,
    Column("username", String(80), primary_key=True), Column("data", Text))
requirements_t = Table(
    "requirements", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("username", String(80), index=True), Column("data", Text), Column("created_at", String(32)))
tasks_t = Table(
    "tasks", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("username", String(80), index=True), Column("title", String(300)), Column("description", Text),
    Column("requirement", Text), Column("documents", Text), Column("priority", String(20)),
    Column("due_date", String(40)), Column("source", String(300)), Column("status", String(30)),
    Column("created_at", String(32)))
documents_t = Table(
    "documents", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("username", String(80), index=True), Column("filename", String(300)), Column("mime", String(100)),
    Column("checklist_item", String(300)), Column("content", LargeBinary), Column("review", Text),
    Column("uploaded_at", String(32)))
activity_t = Table(
    "activity", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("username", String(80), index=True), Column("ts", String(32)), Column("text", Text))


@st.cache_resource(show_spinner="Connecting to database...")
def init_engine():
    url = get_secret("DATABASE_URL")
    note = ""
    if url:
        url = str(url).strip()
        if url.startswith("postgres://"):
            url = url.replace("postgres://", "postgresql+psycopg2://", 1)
        elif url.startswith("postgresql://"):
            url = url.replace("postgresql://", "postgresql+psycopg2://", 1)
        try:
            eng = create_engine(url, pool_pre_ping=True, pool_recycle=300, pool_size=3, max_overflow=2)
            with eng.connect() as c:
                c.execute(text("SELECT 1"))
            metadata.create_all(eng)
            return eng, "Supabase (PostgreSQL)", ""
        except Exception as e:
            note = f"Could not connect to Supabase, using temporary local storage instead. Details: {str(e)[:250]}"
    eng = create_engine("sqlite:///regulaflow.db", connect_args={"check_same_thread": False})
    metadata.create_all(eng)
    return eng, "Local SQLite (temporary - data can be lost on restart)", note


ENGINE, DB_LABEL, DB_NOTE = init_engine()


def q_all(stmt):
    with ENGINE.connect() as c:
        return [dict(r._mapping) for r in c.execute(stmt)]


def q_one(stmt):
    rows = q_all(stmt)
    return rows[0] if rows else None


def run(stmt, params=None):
    with ENGINE.begin() as c:
        return c.execute(stmt, params) if params is not None else c.execute(stmt)


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M")


# ---- users / auth ---------------------------------------------------------------------------
def hash_password(password, salt_hex):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), 200_000).hex()


def register_user(username, password):
    username = username.strip().lower()
    if not re.fullmatch(r"[a-z0-9_.-]{3,40}", username):
        return False, "Username: 3-40 characters, letters/numbers/._- only."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."
    if q_one(select(users_t.c.id).where(users_t.c.username == username)):
        return False, "That username is already taken."
    salt = secrets.token_hex(16)
    run(insert(users_t).values(username=username, salt=salt, pwhash=hash_password(password, salt), created_at=now_str()))
    log_activity(username, "Account created.")
    return True, "Account created. You can log in now."


def login_user(username, password):
    username = username.strip().lower()
    row = q_one(select(users_t).where(users_t.c.username == username))
    if row and secrets.compare_digest(row["pwhash"], hash_password(password, row["salt"])):
        log_activity(username, "Logged in.")
        return True
    log_activity(username or "unknown", "Failed login attempt.")
    return False


def log_activity(user, msg):
    try:
        run(insert(activity_t).values(username=user, ts=now_str(), text=msg))
    except Exception:
        pass


# ---- business profile ------------------------------------------------------------------------
class BusinessProfile(BaseModel):
    name: str
    category: str
    structure: str
    province: str = "Punjab"
    city: str
    location: str
    employees: int
    status: str
    extra: str = ""

    @field_validator("name", "location")
    @classmethod
    def not_blank(cls, v):
        if not str(v).strip():
            raise ValueError("must not be empty")
        return str(v).strip()

    @field_validator("employees")
    @classmethod
    def non_negative(cls, v):
        if v < 0:
            raise ValueError("must be 0 or more")
        return v


def load_profile(user):
    row = q_one(select(businesses_t.c.data).where(businesses_t.c.username == user))
    return json.loads(row["data"]) if row else {}


def save_profile(user, profile):
    exists = q_one(select(businesses_t.c.username).where(businesses_t.c.username == user))
    data = json.dumps(profile)
    if exists:
        run(update(businesses_t).where(businesses_t.c.username == user).values(data=data))
    else:
        run(insert(businesses_t).values(username=user, data=data))


def profile_gaps(profile):
    """Business Profile Agent (rule based): find missing details that affect applicability."""
    gaps = []
    if not profile.get("location"):
        gaps.append("Exact business location / area is missing.")
    if profile.get("status") == "Already operating" and int(profile.get("employees", 0)) == 0:
        gaps.append("Employee count is 0 for an operating business - confirm if there are any staff or helpers.")
    if profile.get("structure") == "Other":
        gaps.append("Business structure is 'Other' - the exact legal structure affects registration requirements.")
    if not profile.get("extra"):
        gaps.append("No extra details given (delivery, seating, packaged food sales, etc.) - these can change requirements.")
    return gaps


# ---- tasks / requirements --------------------------------------------------------------------
def load_tasks(user):
    return q_all(select(tasks_t).where(tasks_t.c.username == user).order_by(tasks_t.c.id))


def load_assessment(user):
    row = q_one(select(requirements_t.c.data).where(requirements_t.c.username == user).order_by(requirements_t.c.id.desc()))
    return json.loads(row["data"]) if row else {}


def save_assessment(user, assessment, tasks):
    old_status = {t["title"]: t["status"] for t in load_tasks(user)}
    run(delete(tasks_t).where(tasks_t.c.username == user))
    run(delete(requirements_t).where(requirements_t.c.username == user))
    run(insert(requirements_t).values(username=user, data=json.dumps(assessment), created_at=now_str()))
    rows = [{
        "username": user, "title": t.title[:300], "description": t.description,
        "requirement": t.related_requirement, "documents": ", ".join(t.required_documents),
        "priority": t.priority, "due_date": t.due_date or "", "source": t.source[:300],
        "status": old_status.get(t.title, "Pending"), "created_at": now_str(),
    } for t in tasks]
    if rows:
        run(insert(tasks_t), rows)


def update_task_status(user, task_id, status):
    run(update(tasks_t).where(tasks_t.c.id == task_id, tasks_t.c.username == user).values(status=status))


# =============================================================================================
# STRUCTURED AI OUTPUT MODELS (Pydantic)
# =============================================================================================
def _to_str(v):
    return "" if v is None else str(v)


def _to_list(v):
    if v is None:
        return []
    if isinstance(v, (str, int, float)):
        return [str(v)]
    return [str(x) for x in v]


class Requirement(BaseModel):
    model_config = ConfigDict(extra="ignore")
    title: str = ""
    authority: str = ""
    classification: str = "Needs Verification"
    explanation: str = ""
    required_documents: List[str] = []
    sources: List[str] = []
    needs_human_review: bool = False

    @field_validator("title", "authority", "explanation", mode="before")
    @classmethod
    def _s(cls, v):
        return _to_str(v)

    @field_validator("required_documents", "sources", mode="before")
    @classmethod
    def _l(cls, v):
        return _to_list(v)

    @field_validator("classification", mode="before")
    @classmethod
    def _c(cls, v):
        v = str(v or "").strip().lower()
        for c in CLASSES:
            if c.lower() == v:
                return c
        return "Needs Verification"

    @field_validator("needs_human_review", mode="before")
    @classmethod
    def _b(cls, v):
        if isinstance(v, str):
            return v.strip().lower() in ("true", "yes", "1")
        return bool(v)


class PlanTask(BaseModel):
    model_config = ConfigDict(extra="ignore")
    title: str = "Task"
    description: str = ""
    related_requirement: str = ""
    required_documents: List[str] = []
    priority: str = "Medium"
    due_date: Optional[str] = None
    source: str = "Needs verification"

    @field_validator("title", "description", "related_requirement", "source", mode="before")
    @classmethod
    def _s(cls, v):
        return _to_str(v)

    @field_validator("required_documents", mode="before")
    @classmethod
    def _l(cls, v):
        return _to_list(v)

    @field_validator("priority", mode="before")
    @classmethod
    def _p(cls, v):
        v = str(v or "").strip().capitalize()
        return v if v in ("High", "Medium", "Low") else "Medium"

    @field_validator("due_date", mode="before")
    @classmethod
    def _d(cls, v):
        if v is None or str(v).strip().lower() in ("", "null", "none", "n/a", "na"):
            return None
        return str(v).strip()


# =============================================================================================
# KNOWLEDGE BASE + RAG (ChromaDB with keyword fallback)
# =============================================================================================
def tokenize(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def chunk_text(s, size=900, overlap=150):
    s = re.sub(r"\s+", " ", s).strip()
    out, start = [], 0
    while start < len(s):
        out.append(s[start:start + size])
        start += size - overlap
    return out


def read_pdf_text(path_or_bytes):
    if fitz is None:
        return ""
    if isinstance(path_or_bytes, (bytes, bytearray)):
        doc = fitz.open(stream=bytes(path_or_bytes), filetype="pdf")
    else:
        doc = fitz.open(path_or_bytes)
    return "\n".join(p.get_text() for p in doc)


def load_source_metadata():
    path = os.path.join(KNOWLEDGE_DIR, "sources.json")
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            items = json.load(f)
        return {i["file"]: i for i in items if isinstance(i, dict) and i.get("file")}
    except Exception:
        return {}


def load_documents():
    docs = []
    for s in STARTER_SOURCES:
        docs.append({"text": s["text"], "meta": {
            "title": s["title"], "department": s["department"], "url": s["url"], "jurisdiction": s["jurisdiction"],
            "city": "All", "publication_date": "", "effective_date": "", "last_verified": "", "version": "",
            "status": "Needs verification", "file": "(starter guide)"}})
    meta_by_file = load_source_metadata()
    if os.path.isdir(KNOWLEDGE_DIR):
        for name in sorted(os.listdir(KNOWLEDGE_DIR)):
            path = os.path.join(KNOWLEDGE_DIR, name)
            low = name.lower()
            try:
                if low.endswith(".pdf"):
                    body = read_pdf_text(path)
                elif low.endswith((".txt", ".md")):
                    with open(path, encoding="utf-8", errors="ignore") as f:
                        body = f.read()
                else:
                    continue
            except Exception:
                continue
            if len(body.strip()) < 20:
                continue
            m = meta_by_file.get(name, {})
            url_guess = re.search(r"URL:\s*(\S+)", body[:500])
            docs.append({"text": body, "meta": {
                "title": str(m.get("title", name)), "department": str(m.get("department", "Unspecified")),
                "url": str(m.get("url", url_guess.group(1) if url_guess else "(file in /knowledge)")),
                "jurisdiction": str(m.get("jurisdiction", "Punjab")), "city": str(m.get("city", "All")),
                "publication_date": str(m.get("publication_date", "")), "effective_date": str(m.get("effective_date", "")),
                "last_verified": str(m.get("last_verified", "")), "version": str(m.get("version", "")),
                "status": str(m.get("status", "Verified" if m else "Unverified")), "file": name}})
    return docs


@st.cache_resource(show_spinner="Building the regulatory knowledge index...")
def build_index():
    docs = load_documents()
    chunks = []
    for d in docs:
        for j, c in enumerate(chunk_text(d["text"])):
            chunks.append({"id": f"{d['meta']['file']}-{j}", "text": c, "meta": d["meta"], "tokens": Counter(tokenize(c))})
    df = Counter()
    for c in chunks:
        df.update(set(c["tokens"].keys()))
    index = {"mode": "keyword", "col": None, "chunks": chunks, "df": df, "n": max(len(chunks), 1),
             "docs": [d["meta"] for d in docs], "error": "", "fingerprint": hashlib.md5(
                 "|".join(c["id"] for c in chunks).encode()).hexdigest()[:10]}
    try:
        import chromadb
        client = chromadb.EphemeralClient()
        try:
            client.delete_collection("regulations")
        except Exception:
            pass
        col = client.create_collection("regulations")
        for i in range(0, len(chunks), 64):
            batch = chunks[i:i + 64]
            col.add(ids=[b["id"] for b in batch], documents=[b["text"] for b in batch],
                    metadatas=[b["meta"] for b in batch])
        index["mode"], index["col"] = "chroma", col
    except Exception as e:
        index["error"] = str(e)[:300]
    return index


def retrieve(query, city, k=4):
    idx = build_index()
    allowed = {"All"} | ({city} if city else set())
    if idx["mode"] == "chroma":
        try:
            col = idx["col"]
            n = max(1, min(k, col.count()))
            res = col.query(query_texts=[query], n_results=n, where={"city": {"$in": list(allowed)}})
            return [{"text": d, "meta": m} for d, m in zip(res["documents"][0], res["metadatas"][0])]
        except Exception:
            pass
    q_tokens = set(tokenize(query))
    scored = []
    for c in idx["chunks"]:
        if c["meta"]["city"] not in allowed:
            continue
        score = 0.0
        for t in q_tokens:
            if t in c["tokens"]:
                score += (1 + math.log(c["tokens"][t])) * math.log(1 + idx["n"] / (1 + idx["df"][t]))
        if score > 0:
            scored.append((score, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [{"text": c["text"], "meta": c["meta"]} for _, c in scored[:k]]


@st.cache_data(ttl=3600, show_spinner=False)
def cached_retrieve(query, city, k, fingerprint):
    return retrieve(query, city, k)


def build_context(queries, city, k_each=4, max_chunks=12):
    fp = build_index()["fingerprint"]
    seen, picked = set(), []
    for q in queries:
        for c in cached_retrieve(q, city, k_each, fp):
            key = (c["meta"]["file"], c["text"][:80])
            if key not in seen:
                seen.add(key)
                picked.append(c)
    picked = picked[:max_chunks]
    lines, infos = [], []
    for i, c in enumerate(picked, 1):
        m = c["meta"]
        lines.append(f"[S{i}] {m['title']} | Dept: {m['department']} | Jurisdiction: {m['jurisdiction']} | "
                     f"URL: {m['url']} | Last verified: {m['last_verified'] or 'unknown'} | Status: {m['status']}\n{c['text']}")
        infos.append({"id": f"S{i}", **{k: m[k] for k in ("title", "department", "url", "jurisdiction", "last_verified", "status")}})
    return "\n\n".join(lines), infos


# =============================================================================================
# GROQ LLM (with retry + optional fallback model)
# =============================================================================================
@st.cache_resource
def get_client(key):
    return Groq(api_key=key)


def ask_llm(system, user, temperature=0.2, json_mode=False, max_tokens=3500):
    key = get_secret("GROQ_API_KEY")
    if not key:
        st.error("GROQ_API_KEY is missing. Add it in Streamlit -> Settings -> Secrets.")
        return None
    models = [get_secret("GROQ_MODEL", DEFAULT_MODEL)]
    if get_secret("GROQ_FALLBACK_MODEL"):
        models.append(get_secret("GROQ_FALLBACK_MODEL"))
    last = None
    for model in models:
        for attempt in range(2):
            try:
                kwargs = dict(model=model, temperature=temperature, max_tokens=max_tokens,
                              messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
                if json_mode and attempt == 0:
                    kwargs["response_format"] = {"type": "json_object"}
                resp = get_client(key).chat.completions.create(**kwargs)
                return resp.choices[0].message.content
            except Exception as e:
                last = e
                time.sleep(1.5 * (attempt + 1))
    st.error(f"The AI request failed after retrying: {str(last)[:300]}")
    return None


def parse_json(s):
    if not s:
        return None
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r"\{.*\}", s, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None


# =============================================================================================
# AGENTS + WORKFLOW
# =============================================================================================
def validate_requirement(req, n_sources):
    """Evidence validation: drop invalid citations; no valid source => Needs Verification + human review."""
    valid = []
    for s in req.sources:
        m = re.search(r"\d+", s)
        if m and 1 <= int(m.group()) <= n_sources:
            valid.append(f"S{int(m.group())}")
    req.sources = sorted(set(valid), key=lambda x: int(x[1:]))
    if not req.sources:
        req.classification = "Needs Verification"
        req.needs_human_review = True
    if req.classification == "Needs Verification":
        req.needs_human_review = True
    return req


def requirement_discovery_agent(profile, context, n_sources, gaps):
    prompt = f"""BUSINESS PROFILE:
{json.dumps(profile, indent=2)}

KNOWN PROFILE GAPS:
{json.dumps(gaps)}

SOURCES:
{context}

TASK: Identify the potentially applicable compliance requirements for this business.
Return ONLY valid JSON (a JSON object) with exactly this shape:
{{"requirements": [{{"title": "", "authority": "", "classification": "Mandatory|Conditionally Applicable|Not Applicable|Informational|Needs Verification",
 "explanation": "plain English with [S#] citations", "required_documents": [], "sources": ["S1"], "needs_human_review": false}}],
 "missing_information": ["questions about missing business details"]}}"""
    data = parse_json(ask_llm(SYSTEM_PROMPT, prompt, json_mode=True))
    if not data:
        return None, []
    reqs = []
    for r in data.get("requirements", []) or []:
        if isinstance(r, dict):
            try:
                reqs.append(validate_requirement(Requirement(**r), n_sources))
            except ValidationError:
                continue
    return reqs, _to_list(data.get("missing_information"))


def compliance_planning_agent(profile, reqs, context):
    compact = [{"title": r.title, "classification": r.classification, "authority": r.authority,
                "required_documents": r.required_documents, "sources": r.sources} for r in reqs
               if r.classification not in ("Not Applicable", "Informational")]
    prompt = f"""BUSINESS PROFILE:
{json.dumps(profile)}

IDENTIFIED REQUIREMENTS:
{json.dumps(compact, indent=2)}

SOURCES:
{context}

TASK: Create a practical, prioritised compliance checklist (one task per action the owner must take).
Return ONLY valid JSON (a JSON object):
{{"tasks": [{{"title": "", "description": "", "related_requirement": "", "required_documents": [],
 "priority": "High|Medium|Low", "due_date": null, "source": "S1 or Needs verification"}}]}}
due_date must be null unless a source explicitly states a date."""
    data = parse_json(ask_llm(SYSTEM_PROMPT, prompt, json_mode=True, max_tokens=3000))
    tasks = []
    if data:
        for t in data.get("tasks", []) or []:
            if isinstance(t, dict):
                try:
                    task = PlanTask(**t)
                except ValidationError:
                    continue
                if task.due_date and task.due_date not in context:   # only keep deadlines found in sources
                    task.due_date = None
                tasks.append(task)
    return tasks


def run_workflow(user, profile, status):
    city = profile["city"]
    gaps = profile_gaps(profile)
    status.update(label="Searching official regulatory sources...")
    cat = profile.get("category", "food business")
    queries = [
        f"{cat} food business license Punjab Food Authority {city}",
        "food safety hygiene requirements inspection",
        "FBR NTN sales tax registration business",
        f"{profile.get('structure', '')} company registration SECP",
        f"employees EOBI PESSI labour registration {profile.get('employees', '')} workers",
        "required documents renewal expiry deadline",
    ]
    context, infos = build_context(queries, city)
    if not infos:
        return None
    status.update(label="Requirement Discovery Agent is analysing your business...")
    reqs, missing = requirement_discovery_agent(profile, context, len(infos), gaps)
    if reqs is None:
        return None
    status.update(label="Compliance Planning Agent is building your action plan...")
    tasks = compliance_planning_agent(profile, reqs, context)
    assessment = {"requirements": [r.model_dump() for r in reqs], "missing": missing, "profile_gaps": gaps,
                  "sources": infos, "created_at": now_str()}
    save_assessment(user, assessment, tasks)
    log_activity(user, f"Compliance assessment run: {len(reqs)} requirements, {len(tasks)} tasks.")
    return assessment


def answer_question(question, profile):
    city = profile.get("city", "")
    context, infos = build_context([question, f"{profile.get('category', '')} {question}"], city, k_each=5, max_chunks=8)
    if not infos:
        return "I could not find any verified source about this in the knowledge base. Please check with the relevant " \
               "official authority or a professional.", []
    prompt = f"""BUSINESS PROFILE (may be empty):
{json.dumps(profile)}

SOURCES:
{context}

QUESTION: {question}

Answer in plain English using ONLY the sources, with [S#] citations. If the sources are insufficient say
'Needs verification' and name which official authority to contact. Be clear and concise."""
    return ask_llm(SYSTEM_PROMPT, prompt, max_tokens=1200), infos


# =============================================================================================
# DOCUMENT INTELLIGENCE (PyMuPDF + Tesseract OCR)
# =============================================================================================
def ocr_available():
    return pytesseract is not None and shutil.which("tesseract") is not None


def ocr_image(img):
    if not ocr_available():
        return ""
    try:
        return pytesseract.image_to_string(img)
    except Exception:
        return ""


def extract_text(data, filename):
    name, note, body = filename.lower(), "", ""
    try:
        if name.endswith(".pdf"):
            body = read_pdf_text(data)
            if len(body.strip()) < 30 and fitz is not None:      # scanned PDF -> OCR
                doc = fitz.open(stream=bytes(data), filetype="pdf")
                parts = []
                for i, page in enumerate(doc):
                    if i >= 5:
                        break
                    pix = page.get_pixmap(dpi=200)
                    parts.append(ocr_image(Image.open(io.BytesIO(pix.tobytes("png")))))
                body, note = "\n".join(parts), "OCR was used"
        elif name.endswith((".png", ".jpg", ".jpeg", ".webp")):
            body, note = ocr_image(Image.open(io.BytesIO(data)).convert("RGB")), "OCR was used"
        else:
            body = data.decode("utf-8", errors="ignore")
    except Exception as e:
        note = f"Could not read the file: {e}"
    return body, note


def parse_date(s):
    s = str(s or "").strip()
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y", "%d %B %Y", "%B %d, %Y", "%d %b %Y", "%d-%b-%Y", "%m/%d/%Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except Exception:
            continue
    return None


def review_document(body):
    prompt = f"""Extract information from this business document text.
Return ONLY a valid JSON object:
{{"document_type": "", "business_name": "", "registration_number": "", "issue_date": "", "expiry_date": "",
 "other_fields": {{}}, "extraction_confidence": "High|Medium|Low"}}
Use "" when a field is not present. Do NOT guess. Do NOT judge authenticity.

DOCUMENT TEXT:
{body[:7000]}"""
    return parse_json(ask_llm(SYSTEM_PROMPT, prompt, json_mode=True, max_tokens=1200))


def compare_with_checklist(result, profile, checklist_item):
    """Compare extracted fields with expected checklist fields. Returns list of (level, message)."""
    findings = []
    for field, label in (("document_type", "Document type"), ("business_name", "Business name"),
                         ("registration_number", "Registration / license number"),
                         ("issue_date", "Issue date"), ("expiry_date", "Expiry date")):
        if not str(result.get(field, "")).strip():
            findings.append(("warning", f"Missing or unreadable: {label}."))
    bn, pn = str(result.get("business_name", "")).lower().strip(), str(profile.get("name", "")).lower().strip()
    if bn and pn:
        ratio = difflib.SequenceMatcher(None, bn, pn).ratio()
        if ratio < 0.7:
            findings.append(("warning", f"Business name on the document ('{result.get('business_name')}') does not clearly "
                                        f"match your profile ('{profile.get('name')}')."))
        else:
            findings.append(("success", "Business name matches your profile."))
    exp = parse_date(result.get("expiry_date"))
    if exp:
        if exp < date.today():
            findings.append(("error", f"This document appears EXPIRED (expiry date {exp})."))
        elif (exp - date.today()).days <= 60:
            findings.append(("warning", f"This document expires soon ({exp})."))
        else:
            findings.append(("success", f"Expiry date is in the future ({exp})."))
    elif str(result.get("expiry_date", "")).strip():
        findings.append(("warning", "Expiry date could not be understood - please check it manually."))
    if checklist_item and checklist_item != "Other / not listed":
        findings.append(("info", f"Uploaded against checklist item: {checklist_item}"))
    if str(result.get("extraction_confidence", "")).lower() == "low":
        findings.append(("warning", "Low extraction confidence - human review recommended."))
    return findings


# =============================================================================================
# UI HELPERS
# =============================================================================================
def show_findings(findings):
    for level, msg in findings:
        {"error": st.error, "warning": st.warning, "success": st.success, "info": st.info}.get(level, st.write)(msg)


def render_assessment(a):
    reqs = a.get("requirements", [])
    sources = {s["id"]: s for s in a.get("sources", [])}
    st.caption(f"Last assessment: {a.get('created_at', '')}")
    for cls in CLASSES:
        group = [r for r in reqs if r.get("classification") == cls]
        if not group:
            continue
        st.markdown(f"#### {CLASS_ICON[cls]} {cls} ({len(group)})")
        for r in group:
            with st.expander(r.get("title") or "Requirement"):
                st.write(f"**Authority:** {r.get('authority') or '-'}")
                st.write(r.get("explanation", ""))
                if r.get("required_documents"):
                    st.write("**Documents:** " + ", ".join(r["required_documents"]))
                if r.get("sources"):
                    for sid in r["sources"]:
                        s = sources.get(sid)
                        if s:
                            st.caption(f"[{sid}] {s['title']} - {s['department']} - {s['url']} - "
                                       f"verified: {s['last_verified'] or 'unknown'} ({s['status']})")
                else:
                    st.caption("No supporting source found - needs verification.")
                if r.get("needs_human_review"):
                    st.warning("👤 Human / professional review recommended.")
    if a.get("missing"):
        st.markdown("#### ❓ Missing information")
        for m in a["missing"]:
            st.write(f"- {m}")
    if a.get("profile_gaps"):
        with st.expander("Profile details that could improve accuracy"):
            for g in a["profile_gaps"]:
                st.write(f"- {g}")


# =============================================================================================
# APP
# =============================================================================================
for key, default in (("user", None), ("chat", []), ("failed", 0), ("demo", False)):
    if key not in st.session_state:
        st.session_state[key] = default

st.title(f"🍽️ {APP_NAME}")
st.caption(TAGLINE)

idx = build_index()

with st.sidebar:
    st.header("Account")
    if st.session_state.user:
        st.success(f"Logged in as **{st.session_state.user}**")
        if st.session_state.demo:
            st.caption("Demo session - data is separate from real accounts.")
        if st.button("Log out"):
            for k in ("user", "chat", "demo"):
                st.session_state[k] = None if k == "user" else ([] if k == "chat" else False)
            st.rerun()
    else:
        t_login, t_reg = st.tabs(["Log in", "Register"])
        with t_login:
            u = st.text_input("Username", key="lu")
            p = st.text_input("Password", type="password", key="lp")
            if st.button("Log in"):
                if st.session_state.failed >= 5:
                    st.error("Too many failed attempts. Please refresh the page and try again later.")
                elif login_user(u, p):
                    st.session_state.user, st.session_state.failed = u.strip().lower(), 0
                    st.rerun()
                else:
                    st.session_state.failed += 1
                    st.error("Wrong username or password.")
        with t_reg:
            ru = st.text_input("Choose username", key="ru")
            rp = st.text_input("Choose password", type="password", key="rp")
            if st.button("Create account"):
                ok, msg = register_user(ru, rp)
                (st.success if ok else st.error)(msg)
        st.divider()
        if st.button("▶ Start demo (no sign-up)"):
            demo_user = f"demo-{secrets.token_hex(3)}"
            save_profile(demo_user, {"name": "Demo Restaurant", "category": "Restaurant", "structure": "Sole proprietorship",
                                     "province": "Punjab", "city": SUPPORTED_CITIES[0], "location": "Gulberg",
                                     "employees": 8, "status": "Planning to start", "extra": "Dine-in and home delivery"})
            st.session_state.user, st.session_state.demo = demo_user, True
            st.rerun()
    st.divider()
    st.caption(f"💾 Database: {DB_LABEL}")
    st.caption(f"📚 Knowledge: {len(idx['docs'])} documents, {len(idx['chunks'])} chunks ({idx['mode']} search)")
    st.caption(f"🤖 Model: {get_secret('GROQ_MODEL', DEFAULT_MODEL)}")
    st.caption("⚠️ RegulaFlow AI provides regulatory information only. It is not legal advice and does not guarantee "
               "compliance. Always verify with the official authority or a qualified professional.")

if DB_NOTE:
    st.warning(DB_NOTE)

user = st.session_state.user
if not user:
    st.info("👈 Register, log in, or click **Start demo** in the sidebar to begin.")
    st.markdown(
        "**RegulaFlow AI** helps food businesses in supported Punjab cities find which regulations may apply, "
        "understand them with official sources, review documents, get a personalised action plan, and track tasks."
    )
    st.stop()

profile = load_profile(user)
tabs = st.tabs(["1️⃣ Business Profile", "2️⃣ Compliance Assessment", "3️⃣ Document Review",
                "4️⃣ Dashboard", "5️⃣ Ask the Assistant", "📚 Knowledge Base"])

# ---------------- Tab 1: profile ----------------
with tabs[0]:
    st.subheader("Your business profile")
    city_options = SUPPORTED_CITIES + ["Other (not supported yet)"]

    def idx_of(options, value):
        return options.index(value) if value in options else 0

    with st.form("profile_form"):
        c1, c2 = st.columns(2)
        name = c1.text_input("Business name", profile.get("name", ""))
        category = c2.selectbox("Business category", BUSINESS_CATEGORIES, index=idx_of(BUSINESS_CATEGORIES, profile.get("category")))
        structure = c1.selectbox("Business structure", BUSINESS_STRUCTURES, index=idx_of(BUSINESS_STRUCTURES, profile.get("structure")))
        c2.text_input("Province", "Punjab", disabled=True)
        city = c1.selectbox("City", city_options, index=idx_of(city_options, profile.get("city")))
        location = c2.text_input("Business location / area", profile.get("location", ""))
        employees = c1.number_input("Number of employees", min_value=0, value=int(profile.get("employees", 0)))
        status_sel = c2.selectbox("Operating status", OPERATING_STATUS, index=idx_of(OPERATING_STATUS, profile.get("status")))
        extra = st.text_area("Anything else relevant (delivery, seating, packaged food sales, etc.)", profile.get("extra", ""))
        if st.form_submit_button("Save profile"):
            try:
                valid = BusinessProfile(name=name, category=category, structure=structure, city=city, location=location,
                                        employees=int(employees), status=status_sel, extra=extra)
                profile = valid.model_dump()
                save_profile(user, profile)
                log_activity(user, "Business profile saved.")
                st.success("Profile saved.")
            except ValidationError:
                st.error("Please fill in the business name and location.")
    if profile.get("city", "").startswith("Other"):
        st.warning("Verified regulatory coverage for this location is not yet available. "
                   "Supported cities: " + ", ".join(SUPPORTED_CITIES))

# ---------------- Tab 2: assessment ----------------
with tabs[1]:
    st.subheader("Requirement discovery & action plan")
    if not profile:
        st.info("Please save your business profile first (Tab 1).")
    elif profile.get("city", "").startswith("Other"):
        st.warning("Verified regulatory information is not yet available for this city.")
    else:
        if st.button("🔍 Run compliance assessment", type="primary"):
            with st.status("Starting...", expanded=True) as status:
                result = run_workflow(user, profile, status)
                if result:
                    status.update(label="Assessment complete!", state="complete")
                else:
                    status.update(label="Assessment failed", state="error")
            if result:
                st.success("Done! Your tasks are on the Dashboard.")
            else:
                st.error("The assessment could not be completed. Check your Groq key/model and try again.")
        saved = load_assessment(user)
        if saved:
            render_assessment(saved)
        if len(idx["docs"]) <= len(STARTER_SOURCES):
            st.info("ℹ️ Only starter guides are loaded, so most results will say 'Needs Verification'. Add official PDFs "
                    "to the `knowledge` folder on GitHub for detailed, source-backed answers.")

# ---------------- Tab 3: document review ----------------
with tabs[2]:
    st.subheader("Document upload & review (optional)")
    st.caption(f"PDF, image (PNG/JPG) or TXT up to {MAX_UPLOAD_MB} MB. "
               + ("OCR is available for scanned documents." if ocr_available() else
                  "OCR is NOT available on this server, so scanned images cannot be read (text PDFs still work)."))
    saved = load_assessment(user)
    checklist = sorted({d for r in saved.get("requirements", []) for d in r.get("required_documents", [])})
    item = st.selectbox("Which checklist item is this document for?", checklist + ["Other / not listed"])
    up = st.file_uploader("Upload document", type=["pdf", "png", "jpg", "jpeg", "txt"])
    if up and st.button("Review document", type="primary"):
        data = up.getvalue()
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            st.error(f"File is too large (max {MAX_UPLOAD_MB} MB).")
        else:
            with st.spinner("Extracting information..."):
                body, note = extract_text(data, up.name)
                if len(body.strip()) < 30:
                    st.warning("Not enough readable text was found. " + (note or "") + " Human review recommended.")
                    result = None
                else:
                    result = review_document(body)
            if result:
                if note:
                    st.caption(note)
                st.json(result)
                findings = compare_with_checklist(result, profile, item)
                show_findings(findings)
                st.caption("RegulaFlow AI cannot certify the authenticity or legal validity of a document.")
                run(insert(documents_t).values(username=user, filename=up.name[:300], mime=up.type or "", checklist_item=item[:300],
                                               content=data, review=json.dumps({"result": result, "findings": findings}),
                                               uploaded_at=now_str()))
                log_activity(user, f"Document uploaded and reviewed: {up.name}")
    docs_rows = q_all(select(documents_t.c.id, documents_t.c.filename, documents_t.c.checklist_item,
                             documents_t.c.uploaded_at, documents_t.c.review).where(documents_t.c.username == user)
                      .order_by(documents_t.c.id.desc()))
    if docs_rows:
        st.markdown("#### Your uploaded documents")
        for d in docs_rows:
            with st.container(border=True):
                c1, c2 = st.columns([5, 1])
                c1.markdown(f"**{d['filename']}**  \n{d['checklist_item'] or ''} - uploaded {d['uploaded_at']}")
                try:
                    show_findings([tuple(f) for f in json.loads(d["review"]).get("findings", [])])
                except Exception:
                    pass
                if c2.button("Delete", key=f"deldoc_{d['id']}"):
                    run(delete(documents_t).where(documents_t.c.id == d["id"], documents_t.c.username == user))
                    log_activity(user, f"Document deleted: {d['filename']}")
                    st.rerun()

# ---------------- Tab 4: dashboard ----------------
with tabs[3]:
    st.subheader("Compliance dashboard")
    tasks = load_tasks(user)
    saved = load_assessment(user)
    reqs = saved.get("requirements", []) if saved else []
    done = sum(1 for t in tasks if t["status"] == "Completed")
    pending = sum(1 for t in tasks if t["status"] in ("Pending", "In Progress"))
    review = sum(1 for t in tasks if t["status"] == "Under Review")
    action = sum(1 for t in tasks if t["priority"] == "High" and t["status"] != "Completed")
    cols = st.columns(5)
    for col, (label, val) in zip(cols, (("Requirements", len(reqs)), ("Completed", done), ("Pending", pending),
                                        ("Under review", review), ("Action required", action))):
        col.metric(label, val)
    if reqs:
        counts = Counter(r.get("classification") for r in reqs)
        st.bar_chart(pd.DataFrame({"Requirements": [counts.get(c, 0) for c in CLASSES]}, index=CLASSES))
    if tasks:
        st.progress(done / len(tasks), text=f"{done} of {len(tasks)} tasks completed")
        st.download_button("⬇ Download checklist (CSV)",
                           pd.DataFrame(tasks).drop(columns=["username", "id", "created_at"]).to_csv(index=False),
                           file_name="compliance_checklist.csv")
        for t in tasks:
            with st.container(border=True):
                c1, c2 = st.columns([4, 1])
                c1.markdown(f"**{t['title']}**  \n_{t['priority']} priority_")
                c1.write(t["description"])
                if t["documents"]:
                    c1.caption(f"Documents: {t['documents']}")
                c1.caption(f"Source: {t['source'] or 'n/a'}" + (f" | Due: {t['due_date']}" if t["due_date"] else ""))
                new_status = c2.selectbox("Status", TASK_STATUSES, index=idx_of(TASK_STATUSES, t["status"]), key=f"st_{t['id']}")
                if new_status != t["status"]:
                    update_task_status(user, t["id"], new_status)
                    log_activity(user, f"Task '{t['title']}' set to {new_status}.")
                    st.rerun()
        deadlines = [t for t in tasks if t["due_date"]]
        if deadlines:
            st.markdown("**Upcoming verified deadlines**")
            st.dataframe(pd.DataFrame([{"Task": t["title"], "Due": t["due_date"], "Source": t["source"]} for t in deadlines]),
                         hide_index=True)
    else:
        st.info("No tasks yet. Run a compliance assessment (Tab 2).")
    act = q_all(select(activity_t.c.ts, activity_t.c.text).where(activity_t.c.username == user)
                .order_by(activity_t.c.id.desc()).limit(8))
    if act:
        st.markdown("**Recent activity**")
        for a in act:
            st.caption(f"{a['ts']} - {a['text']}")

# ---------------- Tab 5: assistant ----------------
with tabs[4]:
    st.subheader("Regulatory AI assistant")
    st.caption("Try: *What licenses may my restaurant require?* - *Which documents are required for food business licensing?* "
               "- *Why does this regulation apply to my business?*")
    for role, msg in st.session_state.chat:
        with st.chat_message(role):
            st.markdown(msg)
    question = st.chat_input("Ask a compliance question...")
    if question:
        st.session_state.chat.append(("user", question))
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching official sources..."):
                ans, infos = answer_question(question, profile)
            if ans:
                st.markdown(ans)
                if infos:
                    with st.expander("Sources used"):
                        for s in infos:
                            st.write(f"**[{s['id']}]** {s['title']} - {s['department']} - {s['url']} "
                                     f"(verified: {s['last_verified'] or 'unknown'}, {s['status']})")
                st.session_state.chat.append(("assistant", ans))
                log_activity(user, "Asked the regulatory assistant a question.")

# ---------------- Tab 6: knowledge base ----------------
with tabs[5]:
    st.subheader("Regulatory knowledge base")
    st.write(f"Search engine: **{'ChromaDB semantic search' if idx['mode'] == 'chroma' else 'keyword search (fallback)'}**")
    if idx["error"]:
        st.caption(f"ChromaDB was unavailable, using keyword search. ({idx['error']})")
    rows = []
    for m in idx["docs"]:
        lv = parse_date(m["last_verified"])
        age = (date.today() - lv).days if lv else None
        flag = "Not verified" if not lv else ("OUTDATED - re-verify" if age > OUTDATED_AFTER_DAYS else "OK")
        rows.append({"Title": m["title"], "Department": m["department"], "Jurisdiction": m["jurisdiction"], "City": m["city"],
                     "Status": m["status"], "Last verified": m["last_verified"] or "-", "Freshness": flag, "URL": m["url"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("To add documents: upload PDF/TXT/MD files into the `knowledge` folder on GitHub and describe them in "
               "`knowledge/sources.json`. Restart the app to re-index.")
    st.caption("Customer documents are stored separately and are never added to this public knowledge base.")
