"""
PSM Smart Hub - Streamlit web app.

    streamlit run app.py
"""

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from chatbot import FacultyBot, build_dataset, evaluate_models, load_intents
from doc_rag import DocumentLibrary, DocumentQA
from language import UI
from poster_reader import (MAX_FILE_MB, SUPPORTED_TYPES, PosterReader,
                           PosterReaderError, get_api_key, make_ics)

DATA = Path(__file__).parent / "data"
st.set_page_config(page_title="PSM Smart Hub", page_icon="🎓", layout="wide")


# ------------------------------------------------------------- loaders
@st.cache_resource(show_spinner="Training the chatbot…")
def get_results_and_bot():
    results = evaluate_models(build_dataset(load_intents()))
    return results, FacultyBot(results["best_model"])


@st.cache_data
def load_profile():
    return json.loads((DATA / "faculty_profile.json").read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Indexing documents…")
def get_library():
    return DocumentLibrary()


@st.cache_resource(show_spinner=False)
def get_reader(key):
    try:
        return PosterReader(key)
    except Exception:
        return None


results, bot = get_results_and_bot()
profile = load_profile()
library = get_library()
api_key = get_api_key(st.secrets)
reader = get_reader(api_key) if api_key else None
doc_qa = DocumentQA(library, reader) if (reader and len(library)) else None

PAGES = ["nav_home", "nav_chat", "nav_poster", "nav_links", "nav_ai"]

def go(page):
    st.session_state.page = page

# ------------------------------------------------------------- sidebar
with st.sidebar:
    lang = st.radio("Language / Bahasa", ["en", "ms"], horizontal=True,
                    format_func=lambda x: "English" if x == "en" else "BM")
    T = UI[lang]
    faculty = f"{profile['name'][lang]} ({profile['short_name']})"
    st.title("🎓 PSM Smart Hub")
    st.radio("Menu", PAGES, key="page", format_func=lambda k: T[k],
             label_visibility="collapsed")
    st.divider()
    show_debug = st.toggle(T["show_conf"], value=False)
    if st.button(T["clear"], width="stretch"):
        st.session_state.messages = []
        st.rerun()

page = st.session_state.page

def tr(field):
    """Pick the current language from a {'en':..., 'ms':...} field."""
    return field.get(lang, field.get("en", "")) if isinstance(field, dict) else field

# ------------------------------------------------------------- home
if page == "nav_home":
    st.title(profile["name"][lang])
    st.caption(profile["university"])
    st.markdown(f"#### {tr(profile['tagline'])}")

    b1, b2, _ = st.columns([1, 1, 3])
    b1.button(f"💬 {T['cta_chat']}", on_click=go, args=("nav_chat",),
              type="primary", width="stretch")
    b2.button(f"🖼️ {T['cta_poster']}", on_click=go, args=("nav_poster",),
              width="stretch")

    m = st.columns(4)
    m[0].metric(T["stat_programmes"], len(profile["programmes"]))
    m[1].metric(T["stat_lecturers"], len(bot.lecturers))
    m[2].metric(T["stat_years"], pd.Timestamp.now().year - profile["established"])
    m[3].metric(T["stat_docs"], len(library))

    left, right = st.columns([3, 2], gap="large")
    with left:
        tabs = st.tabs([T["home_about"], T["home_vision"], T["home_mission"]])
        tabs[0].write(tr(profile["about"]))
        tabs[1].write(tr(profile["vision"]))
        tabs[2].write(tr(profile["mission"]))

        st.subheader(T["home_programmes"])
        for p in profile["programmes"]:
            with st.container(border=True):
                st.markdown(f"**{tr(p['name'])}**")
                st.caption(f"{tr(p['level'])} · {tr(p['duration'])}")
                st.write(tr(p["description"]))

        st.subheader(T["home_expertise"])
        areas = (bot.lecturers["expertise"].str.split(";").explode()
                 .str.strip().str.title().value_counts())
        st.bar_chart(areas, horizontal=True, x_label="", y_label="")

    with right:
        st.subheader(T["home_leadership"])
        for person in profile["leadership"]:
            st.markdown(f"**{tr(person['role'])}**  \n{person['name']} · {person['email']}")

        st.subheader(T["home_find_us"])
        loc = profile["location"]
        st.map(pd.DataFrame({"lat": [loc["latitude"]], "lon": [loc["longitude"]]}),
               zoom=15, height=250)
        c = profile["contact"]
        st.markdown(f"📍 {loc['address']}  \n📞 {c['phone']}  \n📧 {c['email']}  \n"
                    f"🕒 {c['office_hours']}  \n🌐 {c['website']}")

        st.subheader(T["home_docs"])
        if not len(library):
            st.caption(T["home_no_docs"])
        for name, data in library.files.items():
            st.download_button(f"📄 {name}", data, file_name=name,
                               mime="application/pdf", width="stretch")

# ------------------------------------------------------------- chat
elif page == "nav_chat":
    st.header(T["chat_title"].format(faculty=faculty))
    st.session_state.setdefault("messages", [])

    def handle(question):
        # Look at the previous bot intent (instant, no API call)
        last_intent = next(
            (m.get("intent") for m in reversed(st.session_state.messages)
             if m["role"] == "assistant" and m.get("intent")),
            None,
        )

        ql = question.lower()
        query_for_bot = question

        # If the user asks a follow-up like "where to wait the bus?" right after C10
        if last_intent == "bus_to_town" and any(w in ql for w in ["wait", "tunggu", "where", "mana", "stop"]):
            if not any(w in ql for w in ["johor", "sanwa", "la holidays", "kl", "melaka", "kampung", "home"]):
                query_for_bot = "where to wait for c10 bus to kuantan"

        r = bot.respond(query_for_bot, default_lang=lang)
        r["source"] = "written"
        if r["try_documents"] and doc_qa:
            try:
                with st.spinner("…"):
                    found = doc_qa.answer(query_for_bot, r["lang"])
                if found:
                    r.update(answer=found["answer"], sources=found["sources"],
                             source="documents")
            except PosterReaderError as e:
                st.toast(str(e))
        if r.get("intent") == "campus_shuttle":
            r["images"] = [
                (str(DATA / "bus_schedule.jpg"), "UMPSA Paya Besar Campus Shuttle"),
            ]
        elif r.get("intent") == "bus_to_town":
            r["images"] = [
                (str(DATA / "bas_my_c10.png"), "BAS.MY Kuantan C10 — Laluan Gambang"),
            ]
        elif r.get("intent") == "library":
            r["images"] = [
                (str(DATA / "library_hours.png"), "UMPSA Library Opening Hours"),
            ]
        st.session_state.messages += [{"role": "user", "answer": question},
                                      {"role": "assistant", **r}]

    if not st.session_state.messages:
        st.write(T["chat_start"])
        cols = st.columns(3)
        for i, q in enumerate(T["quick"]):
            cols[i % 3].button(q, width="stretch", on_click=handle, args=(q,))

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["answer"])
            for img_path, caption in m.get("images", []):
                st.image(img_path, caption=caption, width="stretch")
            if m.get("sources"):
                st.caption(f"📄 {T['sources']}: " + "; ".join(m["sources"]))
            if show_debug and m["role"] == "assistant":
                st.caption(" · ".join(f"{t}: {p:.0%}" for t, p in m["top"])
                           + f" · lang={m['lang']} · answer={m['source']}")

    if prompt := st.chat_input(T["chat_placeholder"]):
        handle(prompt)
        st.rerun()


# --------------------------------------------------- poster / PDF reader
elif page == "nav_poster":
    st.header(T["nav_poster"])
    st.write("Upload an event poster or programme PDF and ask anything about it, "
             "in English or BM. / Muat naik poster atau PDF program dan tanya apa "
             "sahaja tentangnya.")

    if not reader:
        st.warning("This feature needs a working Gemini API key. Add `GEMINI_API_KEY` "
                   "to `.streamlit/secrets.toml` (locally) or the app's Secrets "
                   "settings on Streamlit Cloud.")
        st.stop()

    @st.cache_data(show_spinner=False, max_entries=50)
    def cached_details(file_hash, _data, name):
        return reader.extract_details(_data, name)

    upload = st.file_uploader(f"Poster / PDF (max {MAX_FILE_MB} MB)",
                              type=list(SUPPORTED_TYPES))
    if not upload:
        st.stop()

    data = upload.getvalue()
    file_hash = hashlib.sha256(data).hexdigest()
    if st.session_state.get("poster_hash") != file_hash:
        st.session_state.poster_hash = file_hash
        st.session_state.poster_chat = []

    try:
        with st.spinner("…"):
            info = cached_details(file_hash, data, upload.name)
    except PosterReaderError as e:
        st.error(str(e))
        st.stop()

    left, right = st.columns([2, 3])
    with left:
        if upload.type.startswith("image/"):
            st.image(data, width="stretch")
        else:
            st.caption(f"📄 {upload.name}")
    with right:
        if not info.get("is_event_or_programme", True):
            st.info("This doesn't look like an event or programme document, "
                    "but you can still ask questions about it below.")
        st.subheader(info.get("title") or "Untitled")
        st.write(info.get("summary", ""))
        labels = {"date": "📅", "time": "🕒", "venue": "📍", "organiser": "🏛️",
                  "target_audience": "👥", "fee": "💰", "registration": "📝",
                  "contact": "📞"}
        for key, icon in labels.items():
            if info.get(key):
                st.markdown(f"{icon} **{key.replace('_', ' ').capitalize()}:** {info[key]}")
        ics = make_ics(info)
        if ics:
            st.download_button("📅 Add to my calendar", ics, file_name="event.ics",
                               mime="text/calendar")

    st.divider()
    st.caption(f"Answers come only from this file · model: {reader.model}")
    for role, text in st.session_state.poster_chat:
        with st.chat_message(role):
            st.markdown(text)

    if question := st.chat_input("e.g. 'Do I need to register?' / 'Perlu daftar ke?'"):
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("…"):
                    answer = reader.ask(data, upload.name, question,
                                        st.session_state.poster_chat[-6:])
            except PosterReaderError as e:
                answer = f"⚠️ {e}"
            st.markdown(answer)
        st.session_state.poster_chat += [("user", question), ("assistant", answer)]

# --------------------------------------------------------- quick links
elif page == "nav_links":
    st.header(T["links_title"])
    st.caption(T["links_sub"])

    links = profile.get("quick_links", [])
    for row in range(0, len(links), 2):
        cols = st.columns(2)
        for col, item in zip(cols, links[row : row + 2]):
            with col.container(border=True, height=235):
                st.subheader(tr(item["title"]))
                st.write(tr(item["description"]))
                st.link_button(T["open_link"], item["url"], width="stretch")

# ------------------------------------------------------- model insights
else:
    st.header(T["nav_ai"])
    st.write(
        "Every question goes through a hybrid pipeline:\n"
        "1. **Language detection** picks English or BM for the reply.\n"
        "2. **Intent classification** (TF-IDF + the best of four ML models) "
        "decides the topic.\n"
        "3. For topics covered by official documents, **retrieval-augmented "
        "generation (RAG)** finds the most relevant PDF pages, even for BM "
        "questions about English documents, and Gemini answers only from them, "
        "citing the page.\n"
        "4. **Guardrails**: low-confidence questions are rejected, and if the "
        "documents don't contain the answer, the written answer is used instead."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training phrases", results["n_samples"])
    c2.metric("Topics (intents)", results["n_intents"])
    c3.metric("Test accuracy", f"{results['test_accuracy']:.1%}")
    c4.metric("PDF pages indexed", len(library.pages))

    st.subheader("Model comparison")
    comp = results["comparison"].copy()
    st.bar_chart(comp.set_index("model")["cv_f1_macro"], horizontal=True)
    st.dataframe(comp.style.format({c: "{:.3f}" for c in comp.columns if c != "model"}),
                 hide_index=True, width="stretch")
    st.caption(f"Selected model: **{results['best_model']}** (highest macro F1).")

    left, right = st.columns(2)
    with left:
        st.subheader("Performance per topic")
        st.dataframe(results["report"].style.format("{:.2f}"), width="stretch")
    with right:
        st.subheader("Confusion matrix (test set)")
        cm = results["confusion"]
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.imshow(cm.values, cmap="Blues")
        ax.set_xticks(range(len(cm)), cm.columns, rotation=60, ha="right")
        ax.set_yticks(range(len(cm)), cm.index)
        for i in range(len(cm)):
            for j in range(len(cm)):
                if cm.values[i, j]:
                    ax.text(j, i, cm.values[i, j], ha="center", va="center")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        fig.tight_layout()
        st.pyplot(fig)

    st.subheader("Try it")
    q = st.text_input("Type any question to see how the AI processes it")
    if q:
        r = bot.respond(q, default_lang=lang)
        st.write(f"Detected language: **{r['lang']}** · "
                 f"try documents: **{r['try_documents']}**")
        st.dataframe([{"intent": t, "confidence": f"{p:.1%}"} for t, p in r["top"]],
                     hide_index=True, width="stretch")
        hits = library.search(q)
        if hits:
            st.write("Most relevant PDF pages (retrieval step):")
            st.dataframe([{"document": d, "page": p, "similarity": round(s, 3)}
                          for d, p, s in hits], hide_index=True, width="stretch")
