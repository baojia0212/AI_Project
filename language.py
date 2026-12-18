"""
Bilingual support (English / Bahasa Melayu).

detect_language() is a lightweight rule-based classifier: it counts common
Malay function words and campus terms in the question. Replies are given in
the language the student used; the sidebar setting is the fallback for very
short or mixed messages such as "hi" or "ok".
"""

import re

MALAY_WORDS = {
    # question words and function words
    "apa", "apakah", "siapa", "bila", "bilakah", "mana", "manakah", "berapa",
    "bagaimana", "macam", "mcm", "kenapa", "mengapa", "boleh", "saya", "aku",
    "kami", "kita", "awak", "nak", "hendak", "mahu", "ke", "kah", "yang",
    "dan", "atau", "untuk", "utk", "di", "dari", "daripada", "dengan", "dgn",
    "ini", "itu", "ada", "tak", "tidak", "x", "ialah", "adalah", "perlu",
    "kena", "sudah", "dah", "belum", "lagi", "juga", "pun", "tu", "ni",
    "sila", "tolong", "nya", "pukul", "hari", "minggu",
    # campus vocabulary
    "kursus", "yuran", "dekan", "timbalan", "pensyarah", "fakulti", "pusat",
    "bas", "pergi", "balik", "rumah", "bandar", "terima", "kasih", "selamat",
    "pagi", "petang", "malam", "jadual", "pendaftaran", "daftar", "subjek",
    "tahun", "jam", "kredit", "penasihat", "akademik", "perpustakaan",
    "makmal", "pejabat", "alamat", "hubungi", "biasiswa", "pengajian",
    "senarai", "program", "struktur", "jumpa", "tinggal", "hai", "helo",
}


def detect_language(text: str, default: str = "en") -> str:
    """Return 'ms' or 'en'."""
    words = re.findall(r"[a-z]+", text.lower())
    if not words:
        return default
    hits = sum(w in MALAY_WORDS for w in words)
    if len(words) <= 2 and hits == 0:
        return default
    return "ms" if hits / len(words) >= 0.25 else "en"


LANG_NAMES = {"en": "English", "ms": "Bahasa Melayu"}

# UI text. Keep keys identical in both languages.
UI = {
    "en": {
        "nav_home": "Home", "nav_chat": "AI Assistant",
        "nav_poster": "Ask about a poster", 
        "nav_links": "Quick Links",
        "nav_ai": "How the AI works",
        "links_title": "Student Quick Links",
        "links_sub": "Direct access to essential university and faculty portals.",
        "open_link": "Open Portal ↗",
        "language": "Language", "show_conf": "Show AI confidence",
        "clear": "Clear chat",
        "chat_title": "Ask me anything about {faculty}",
        "chat_start": "Not sure where to start? Tap a question:",
        "chat_placeholder": "Type your question in English or BM…",
        "sources": "Sources",
        "quick": ["What is the course structure?", "How much is the course fee?",
                  "Who is the dean?", "Who are the lecturers?",
                  "Who is my academic advisor?", "How do I take the bus to town?"],
        "fallback": ("Sorry, I'm not sure I understood that. 🤔 Try asking about "
                     "course structure, fees, the dean, lecturers, academic "
                     "advisors or campus buses."),
        "home_about": "About us", "home_vision": "Vision", "home_mission": "Mission",
        "home_programmes": "Programmes", "home_leadership": "Leadership",
        "home_find_us": "Find us", "home_docs": "Official documents",
        "home_no_docs": "No documents yet. Add PDFs to data/documents/.",
        "home_expertise": "Lecturers' areas of expertise",
        "stat_programmes": "Programmes", "stat_lecturers": "Lecturers",
        "stat_years": "Years established", "stat_docs": "Official documents",
        "cta_chat": "Ask the AI assistant", "cta_poster": "Read a poster",
        "download": "Download",
    },
    "ms": {
        "nav_home": "Utama", "nav_chat": "Pembantu AI",
        "nav_poster": "Tanya tentang poster",
        "nav_links": "Pautan Pantas", 
        "nav_ai": "Cara AI berfungsi",
        "links_title": "Pautan Pantas Pelajar",
        "links_sub": "Akses terus ke portal utama universiti dan fakulti.",
        "open_link": "Buka Portal ↗",
        "language": "Bahasa", "show_conf": "Tunjuk keyakinan AI",
        "clear": "Kosongkan sembang",
        "chat_title": "Tanya apa sahaja tentang {faculty}",
        "chat_start": "Tak pasti nak mula? Pilih soalan:",
        "chat_placeholder": "Taip soalan anda dalam BM atau English…",
        "sources": "Sumber",
        "quick": ["Apakah struktur kursus?", "Berapa yuran pengajian?",
                  "Siapa dekan fakulti?", "Siapa pensyarah di fakulti?",
                  "Siapa penasihat akademik saya?", "Macam mana nak naik bas ke bandar?"],
        "fallback": ("Maaf, saya kurang faham soalan itu. 🤔 Cuba tanya tentang "
                     "struktur kursus, yuran, dekan, pensyarah, penasihat akademik "
                     "atau bas kampus."),
        "home_about": "Tentang kami", "home_vision": "Visi", "home_mission": "Misi",
        "home_programmes": "Program", "home_leadership": "Kepimpinan",
        "home_find_us": "Lokasi kami", "home_docs": "Dokumen rasmi",
        "home_no_docs": "Belum ada dokumen. Tambah PDF dalam data/documents/.",
        "home_expertise": "Bidang kepakaran pensyarah",
        "stat_programmes": "Program", "stat_lecturers": "Pensyarah",
        "stat_years": "Tahun ditubuhkan", "stat_docs": "Dokumen rasmi",
        "cta_chat": "Tanya pembantu AI", "cta_poster": "Baca poster",
        "download": "Muat turun",
    },
}

# Malay -> English campus glossary, used to expand questions before searching
# English documents (and vice versa), so a BM question can still find the
# right page in an English PDF.
GLOSSARY = {
    "yuran": "fee fees", "kursus": "course", "struktur": "structure",
    "subjek": "subject course", "jam kredit": "credit hours", "kredit": "credit",
    "tahun": "year", "pensyarah": "lecturer", "dekan": "dean",
    "timbalan": "deputy", "pendaftaran": "registration", "daftar": "register",
    "program": "programme program", "latihan industri": "industrial training internship",
    "projek tahun akhir": "final year project", "biasiswa": "scholarship",
    "pengajian": "study tuition", "teras": "core", "elektif": "elective",
    "prasyarat": "prerequisite", "sarjana muda": "bachelor degree",
    "pascasiswazah": "postgraduate", "tempatan": "local",
    "antarabangsa": "international", "kemasukan": "admission",
    "asrama": "hostel accommodation", "kolej kediaman": "residential college",
    "bayaran": "payment", "matematik": "mathematics", "statistik": "statistics",
    "visi": "vision", "misi": "mission", "kemudahan": "facilities",
    "yuran asrama": "hostel fee accommodation",
    "tuition": "yuran pengajian perkuliahan",
    "exam": "examination final", 
    "sem 1": "semester i 1", 
    "sem 2": "semester ii 2", 
    "peperiksaan": "examination exam"
}


def expand_query(text: str) -> str:
    """Append English (and Malay) equivalents of glossary terms in the question."""
    low = text.lower()
    extra = [en for ms, en in GLOSSARY.items() if re.search(rf"\b{re.escape(ms)}\b", low)]
    extra += [ms for ms, en in GLOSSARY.items()
              if any(re.search(rf"\b{w}\b", low) for w in en.split())]
    return " ".join([text] + extra)
