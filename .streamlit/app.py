import re
from io import BytesIO
import faiss
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="HEC Knowledge Assistant", page_icon="🎓", layout="wide")

st.markdown("""
<style>
    .header-card {
        background: linear-gradient(120deg, #115E59 0%, #0F766E 60%, #14B8A6 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.2rem;
    }
    .header-card h1 { color: #FFFFFF !important; margin: 0; font-size: 1.8rem; }
    .header-card p { color: #CCFBF1 !important; margin: 0.35rem 0 0 0; font-size: 0.95rem; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

def get_groq_client():
    api_key = st.secrets.get("GROQ_API_KEY", None)
    if not api_key:
        st.error("Missing GROQ_API_KEY in Streamlit Secrets.")
        st.stop()
    return Groq(api_key=api_key)

def detect_year(filename: str, text: str) -> str:
    match = re.search(r"\b(202[0-9])\b", filename) or re.search(r"\b(202[0-9])\b", text[:400])
    return match.group(1) if match else "N/A"

def detect_section(text: str) -> str:
    for line in text.splitlines():
        clean = line.strip()
        if re.match(r"^(\d+\.|[A-Z]\.|Annexure|Appendix|Table of Contents)", clean) and len(clean) < 85:
            return clean
    return "General Section"

def process_pdfs(uploaded_files, embedder):
    chunks = []
    for uf in uploaded_files:
        reader = PdfReader(BytesIO(uf.read()))
        full_first_page = reader.pages[0].extract_text() or "" if reader.pages else ""
        doc_year = detect_year(uf.name, full_first_page)

        for page_num, page in enumerate(reader.pages, start=1):
            raw_text = (page.extract_text() or "").strip()
            if not raw_text:
                continue
            section = detect_section(raw_text)
            start = 0
            while start < len(raw_text):
                piece = raw_text[start:start + 600].strip()
                if piece:
                    chunks.append({
                        "filename": uf.name,
                        "page": page_num,
                        "year": doc_year,
                        "section": section,
                        "text": piece,
                    })
                start += 500

    if not chunks:
        return [], None

    vecs = embedder.encode([c["text"] for c in chunks], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    return chunks, index

def search_chunks(query: str, chunks: list[dict], index, embedder, filter_choice: str, top_k: int = 4):
    q_vec = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    scores, indices = index.search(q_vec, len(chunks))

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1 or float(score) < 0.28:
            continue
        item = chunks[int(idx)].copy()
        if filter_choice != "All Documents":
            if filter_choice.startswith("Doc: ") and item["filename"] != filter_choice[5:]:
                continue
            if filter_choice.startswith("Section: ") and item["section"] != filter_choice[9:]:
                continue
        item["score"] = round(float(score), 3)
        results.append(item)
        if len(results) >= top_k:
            break
    return results

def generate_answer(query: str, retrieved: list[dict], model_name: str) -> str:
    client = get_groq_client()
    context = "\n\n---\n\n".join(
        f"[File: {r['filename']} | Year: {r['year']} | Section: {r['section']} | Page: {r['page']}]\n{r['text']}"
        for r in retrieved
    )
    sys_prompt = (
        "You are an Enterprise Knowledge Assistant for HEC Policy Documents. "
        "Answer ONLY using the provided uploaded documents below. "
        "If the required answer is not present in the documents, reply exactly: "
        "'I cannot find the intended information from the uploaded documents.' "
        "Do not guess or generate synthetic information."
    )
    res = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
        ],
        temperature=0.0,
    )
    return res.choices[0].message.content

for key, val in {"file_sig": None, "chunks": [], "index": None, "history": []}.items():
    if key not in st.session_state:
        st.session_state[key] = val

embedder = load_embedder()

st.markdown("""
<div class="header-card">
    <h1>🎓 HEC Enterprise Knowledge Assistant</h1>
    <p>Upload official policy PDFs, filter by document or section, and get strictly grounded answers with exact source citations.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("📂 Document Controls")
    uploaded_pdfs = st.file_uploader("Upload Multiple PDF Documents", type=["pdf"], accept_multiple_files=True)

    if uploaded_pdfs:
        sig = tuple((f.name, f.size) for f in uploaded_pdfs)
        if st.session_state.file_sig != sig:
            with st.spinner("Analyzing documents & building FAISS embeddings..."):
                chunks, index = process_pdfs(uploaded_pdfs, embedder)
                st.session_state.chunks = chunks
                st.session_state.index = index
                st.session_state.file_sig = sig

    filter_options = ["All Documents"]
    if st.session_state.chunks:
        docs = sorted(set(f"Doc: {c['filename']}" for c in st.session_state.chunks))
        secs = sorted(set(f"Section: {c['section']}" for c in st.session_state.chunks))
        filter_options.extend(docs + secs)

    selected_filter = st.selectbox("🔍 Filter Search Scope", filter_options)

    selected_model = st.selectbox(
        "🤖 Select Groq Model",
        options=[
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "llama-3.1-8b-instant",
        ],
        index=0,
    )

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.history = []
        st.rerun()

if st.session_state.chunks:
    c1, c2, c3 = st.columns(3)
    c1.metric("Uploaded PDFs", len(set(c["filename"] for c in st.session_state.chunks)))
    c2.metric("Indexed Chunks", len(st.session_state.chunks))
    c3.metric("Active Filter", selected_filter)

    for entry in st.session_state.history:
        with st.chat_message("user"):
            st.write(entry["q"])
        with st.chat_message("assistant"):
            st.write(entry["a"])
            with st.expander("📑 Source Metadata & Exact Document Text"):
                for i, s in enumerate(entry["sources"], 1):
                    st.markdown(
                        f"**{i}. {s['filename']}** | Page: `{s['page']}` | Year: `{s['year']}` | "
                        f"Section: `{s['section']}` | Score: `{s['score']}`"
                    )
                    st.info(s["text"])

    question = st.chat_input("Ask a question from your uploaded HEC documents...")
    if question:
        with st.chat_message("user"):
            st.write(question)

        with st.spinner("Searching FAISS index and generating grounded answer..."):
            hits = search_chunks(question, st.session_state.chunks, st.session_state.index, embedder, selected_filter)
            if not hits:
                answer = "I cannot find the intended information from the uploaded documents."
            else:
                answer = generate_answer(question, hits, selected_model)

        with st.chat_message("assistant"):
            st.write(answer)
            if hits:
                with st.expander("📑 Source Metadata & Exact Document Text", expanded=True):
                    for i, s in enumerate(hits, 1):
                        st.markdown(
                            f"**{i}. {s['filename']}** | Page: `{s['page']}` | Year: `{s['year']}` | "
                            f"Section: `{s['section']}` | Score: `{s['score']}`"
                        )
                        st.info(s["text"])

        st.session_state.history.append({"q": question, "a": answer, "sources": hits})
else:
    st.info("👈 Upload your HEC PDF documents in the left sidebar to begin.")
