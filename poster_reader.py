"""
Poster / PDF reader using Google Gemini (multimodal LLM).

Students upload an event poster (image) or programme PDF. The model:
  1. extracts key details into a fixed JSON structure (information extraction)
  2. answers follow-up questions grounded ONLY in the uploaded file (guardrail)

Set the API key in .streamlit/secrets.toml or as an environment variable:
    GEMINI_API_KEY = "your-key"
Optionally pin a model:
    GEMINI_MODEL = "gemini-x.y-flash"
"""

import json
import os
import re
from datetime import datetime, timedelta, timezone

from google import genai
from google.genai import errors, types

MAX_FILE_MB = 10
SUPPORTED_TYPES = {
    "png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
    "webp": "image/webp", "pdf": "application/pdf",
}

# Fields extracted from every poster; also used by the evaluation script
FIELDS = ["title", "summary", "date", "start_date", "end_date", "time",
          "venue", "organiser", "target_audience", "fee",
          "registration", "contact"]

DETAIL_SCHEMA = {
    "type": "object",
    "properties": {
        "is_event_or_programme": {"type": "boolean",
            "description": "False if the file is not an event, activity or programme document."},
        "title": {"type": "string"},
        "summary": {"type": "string",
            "description": "2-3 sentence plain-language explanation of what this is about and who it is for."},
        "date": {"type": "string", "description": "Date(s) exactly as written on the file."},
        "start_date": {"type": "string", "description": "ISO date YYYY-MM-DD, or empty if unknown."},
        "end_date": {"type": "string", "description": "ISO date YYYY-MM-DD, or empty if unknown."},
        "time": {"type": "string"},
        "venue": {"type": "string"},
        "organiser": {"type": "string"},
        "target_audience": {"type": "string"},
        "fee": {"type": "string", "description": "Fee or 'Free'; empty if not stated."},
        "registration": {"type": "string", "description": "How/where to register and deadline."},
        "contact": {"type": "string"},
        "language": {"type": "string", "description": "Main language of the file, e.g. English or Malay."},
    },
    "required": ["is_event_or_programme", "title", "summary"] + FIELDS[2:],
}

EXTRACT_PROMPT = """You read event posters and programme documents for university students.
Extract the details of the uploaded file into the JSON schema.
Rules:
- Use ONLY information visible in the file. Never guess or invent details.
- If a field is not stated in the file, return an empty string for it.
- Write the summary in simple English, even if the file is in Malay."""

QA_SYSTEM = """You help a university student understand an uploaded poster or document.
Rules:
- Answer ONLY from the uploaded file. If the answer is not in the file, say clearly
  that the file does not mention it and suggest contacting the organiser.
- Never invent dates, fees, venues, links or names.
- Reply in the same language as the student's question (English or Malay).
- Keep answers short and clear."""


class PosterReaderError(Exception):
    """Readable error for the Streamlit UI."""


def get_api_key(secrets=None):
    if secrets is not None:
        try:
            return secrets["GEMINI_API_KEY"]
        except Exception:  # no secrets file or key missing
            pass
    return os.environ.get("GEMINI_API_KEY")


def pick_model(client, preferred=None):
    """Use GEMINI_MODEL if set, else the newest stable 'flash' model that
    supports generateContent (model names change often, so we look it up)."""
    if preferred:
        return preferred
    candidates = []
    for m in client.models.list():
        name = m.name.removeprefix("models/")
        if "generateContent" not in (m.supported_actions or []):
            continue
        match = re.fullmatch(r"gemini-(\d+(?:\.\d+)?)-flash(-lite)?(-preview.*|-\d+)?", name)
        if not match:
            continue
        version = float(match.group(1))
        stable = match.group(3) is None
        lite = match.group(2) is not None
        candidates.append((stable, version, not lite, name))
    if not candidates:
        raise PosterReaderError("No suitable Gemini model found for this API key.")
    return max(candidates)[-1]


class PosterReader:
    def __init__(self, api_key, model=None):
        if not api_key:
            raise PosterReaderError("Missing GEMINI_API_KEY.")
        self.client = genai.Client(api_key=api_key)
        self.model = pick_model(self.client, model or os.environ.get("GEMINI_MODEL"))

    @staticmethod
    def file_part(data: bytes, filename: str):
        ext = filename.rsplit(".", 1)[-1].lower()
        if ext not in SUPPORTED_TYPES:
            raise PosterReaderError(f"Unsupported file type: .{ext}")
        if len(data) > MAX_FILE_MB * 1024 * 1024:
            raise PosterReaderError(f"File is larger than {MAX_FILE_MB} MB.")
        return types.Part.from_bytes(data=data, mime_type=SUPPORTED_TYPES[ext])

    def _call(self, contents, config):
        try:
            return self.client.models.generate_content(
                model=self.model, contents=contents, config=config)
        except errors.ClientError as e:
            if e.code == 429:
                raise PosterReaderError(
                    "The free Gemini quota is used up for now. Wait a minute "
                    "(or until tomorrow for the daily limit) and try again.") from e
            raise PosterReaderError(f"Gemini request failed: {e.message}") from e
        except errors.ServerError as e:
            raise PosterReaderError("Gemini is busy right now. Try again shortly.") from e

    def generate(self, contents, config):
        """Public wrapper so other modules (e.g. document Q&A) share the client."""
        return self._call(contents, config)

    def extract_details(self, data: bytes, filename: str) -> dict:
        resp = self._call(
            [self.file_part(data, filename), EXTRACT_PROMPT],
            types.GenerateContentConfig(
                temperature=0,
                response_mime_type="application/json",
                response_json_schema=DETAIL_SCHEMA,
            ))
        try:
            return json.loads(resp.text)
        except (json.JSONDecodeError, TypeError) as e:
            raise PosterReaderError("Couldn't read the details from this file.") from e

    def ask(self, data: bytes, filename: str, question: str, history=None) -> str:
        """Answer a question about the file. history = [(role, text), ...]"""
        contents = [types.Content(role="user", parts=[
            self.file_part(data, filename),
            types.Part.from_text(text="Here is the file I want to ask about."),
        ])]
        for role, text in (history or []):
            contents.append(types.Content(
                role="model" if role == "assistant" else "user",
                parts=[types.Part.from_text(text=text)]))
        contents.append(types.Content(role="user",
                                      parts=[types.Part.from_text(text=question)]))
        resp = self._call(contents, types.GenerateContentConfig(
            temperature=0.2, system_instruction=QA_SYSTEM))
        return (resp.text or "").strip() or "Sorry, I couldn't answer that."


def make_ics(details: dict):
    """Build an all-day calendar event (.ics) from extracted dates, or None."""
    try:
        start = datetime.strptime(details.get("start_date", ""), "%Y-%m-%d")
    except ValueError:
        return None
    try:
        end = datetime.strptime(details.get("end_date", ""), "%Y-%m-%d")
    except ValueError:
        end = start
    clean = lambda s: (s or "").replace("\n", " ").replace(",", "\\,").replace(";", "\\;")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return "\r\n".join([
        "BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//PSM Smart Hub//EN",
        "BEGIN:VEVENT",
        f"UID:{stamp}-{abs(hash(details.get('title', '')))}@psm-smart-hub",
        f"DTSTAMP:{stamp}",
        f"DTSTART;VALUE=DATE:{start:%Y%m%d}",
        f"DTEND;VALUE=DATE:{end + timedelta(days=1):%Y%m%d}",
        f"SUMMARY:{clean(details.get('title'))}",
        f"LOCATION:{clean(details.get('venue'))}",
        f"DESCRIPTION:{clean(details.get('time'))} {clean(details.get('summary'))}",
        "END:VEVENT", "END:VCALENDAR", "",
    ])
