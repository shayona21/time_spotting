"""
transcribe.py - transcribe each spotted segment with Gemini (audio -> text).

Used by tcr_mark.py when --transcribe is given. Each segment's audio is cut from the
file with ffmpeg and sent to Gemini in small batches (about 20 segments per request,
each labelled with its number), so every transcription comes back matched to its own
TCR IN / OUT. Gemini also reports how sure it is; unclear segments are flagged for a
human to check instead of being guessed.

Needs GEMINI_API_KEY (environment or a .env file next to this script). No pip packages:
the Gemini REST API is called with urllib.
"""

import base64
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL = os.environ.get("GEMINI_TRANSCRIBE_MODEL", "gemini-2.5-flash")
API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

SAMPLE_RATE = 16000          # speech recognition needs no more than 16 kHz mono
PAD_SECONDS = 0.15           # a little audio either side so first/last words aren't clipped
MAX_SEGMENTS_PER_REQUEST = 20
MAX_AUDIO_PER_REQUEST = 120.0   # seconds of audio per request
MAX_SEGMENT_SECONDS = 60.0      # longer segments are sent on their own, trimmed to this
PARALLEL_REQUESTS = 4
RETRIES = 3

SCRIPTS = ("roman", "native")

# Language the user says the episode is in -> its native script. "auto" = Gemini decides.
LANGUAGES = {
    "Hindi": "Devanagari",
    "Tamil": "Tamil script",
    "Telugu": "Telugu script",
    "Kannada": "Kannada script",
    "Malayalam": "Malayalam script",
    "Marathi": "Devanagari",
    "Bengali": "Bengali script",
    "Gujarati": "Gujarati script",
    "Punjabi": "Gurmukhi",
    "Odia": "Odia script",
    "English": "Latin letters",
}
AUTO = "auto"

# One example per language for the Roman-script rule (others get the general rule).
ROMAN_EXAMPLES = {
    "Hindi": "kya kar rahe ho",
    "Tamil": "enna panra",
    "Telugu": "em chestunnavu",
    "Kannada": "enu madtha idiya",
    "Malayalam": "entha cheyyunne",
    "Marathi": "kay kartoys",
}

PROMPT = """You are transcribing dialogue from a TV episode for a dubbing studio.
{language_line}

You will receive numbered audio segments. Transcribe each one exactly as spoken.

Rules:
- Write the transcription in {script}.{roman_rule}
- English words stay in English spelling.
- Write only what is actually said. Never guess, complete, translate or summarise.
- Non-speech sounds: write them in square brackets, e.g. [laughs], [coughs], [sighs],
  [breath], [crying], [shouting]. A segment with no speech gets only the sound tag.
- If a word or part is not clear, write [unclear] in its place.

Judge your own transcription honestly for every segment:
- confidence "high": every word clearly heard.
- confidence "medium": mostly clear, but a word or two is uncertain.
- confidence "low": you could not understand most of it, {language_check}it is a
  language you cannot transcribe well, the audio is too noisy or music-heavy, or several
  people talk over each other.
- When confidence is not "high", say briefly why in "issue" (e.g. "background music",
  "overlapping voices", "unsure if Marathi or Hindi", "too short").
- Set "language" to the language you hear (e.g. "Hindi", "Tamil", "Hindi+English").

Return one result for every segment number you were given."""



def build_prompt(script, language):
    """The instructions for Gemini, for the chosen script and episode language."""
    if language == AUTO:
        language_line = ("The language may be Hindi, Tamil, Telugu, Kannada, English or another "
                         "Indian language, often mixed with English words.")
        language_check = "you are not sure which language it is, "
        native = ("the native script of the language being spoken (e.g. Devanagari for Hindi, "
                  "Tamil script for Tamil, Telugu script for Telugu, Kannada script for Kannada)")
        example = ('Hindi "kya kar rahe ho", Tamil "enna panra", Telugu "em chestunnavu"')
    else:
        language_line = (f"The dialogue is in {language}, often mixed with English words. "
                         f"If a segment is clearly in another language, transcribe it in that "
                         f"language and say so in \"issue\".")
        language_check = f"it is not in {language}, "
        native = f"{LANGUAGES[language]}, the native script of {language}"
        example = (f'{language} "{ROMAN_EXAMPLES[language]}"' if language in ROMAN_EXAMPLES
                   else "")
    if script == "roman":
        target = "Roman (Latin) letters"
        rule = (" Use simple, common romanisation without accent marks, the way people "
                "type their language in Roman letters" + (f" (e.g. {example})." if example else "."))
    else:
        target, rule = native, ""
    return PROMPT.format(language_line=language_line, language_check=language_check,
                         script=target, roman_rule=rule)


SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "id": {"type": "INTEGER"},
            "text": {"type": "STRING"},
            "language": {"type": "STRING"},
            "confidence": {"type": "STRING", "enum": ["high", "medium", "low"]},
            "issue": {"type": "STRING"},
        },
        "required": ["id", "text", "confidence"],
    },
}


def api_key():
    """GEMINI_API_KEY from the environment, or from a .env file next to this script."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    env_file = Path(__file__).resolve().parent / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "GEMINI_API_KEY":
                return value.strip().strip('"').strip("'")
    return ""


def cut_segment(audio, start, end):
    """Cut one segment (plus a little padding) as 16 kHz mono WAV bytes."""
    start = max(0.0, start - PAD_SECONDS)
    length = min(end + PAD_SECONDS - start, MAX_SEGMENT_SECONDS)
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
         "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(audio),
         "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", "-f", "wav", "pipe:1"],
        capture_output=True, timeout=120,
    )
    if out.returncode != 0 or len(out.stdout) <= 44:
        raise RuntimeError(f"ffmpeg could not cut {start:.2f}s: {out.stderr.decode()[-300:]}")
    return out.stdout


def make_batches(segments):
    """Group (index, start, end) into requests of at most 20 segments / 120 s of audio."""
    batches, current, seconds = [], [], 0.0
    for index, (start, end) in enumerate(segments):
        length = min(end - start, MAX_SEGMENT_SECONDS) + 2 * PAD_SECONDS
        if current and (len(current) >= MAX_SEGMENTS_PER_REQUEST
                        or seconds + length > MAX_AUDIO_PER_REQUEST):
            batches.append(current)
            current, seconds = [], 0.0
        current.append((index, start, end))
        seconds += length
    if current:
        batches.append(current)
    return batches


def _post(body, key):
    request = urllib.request.Request(
        API_URL.format(model=MODEL),
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
        method="POST",
    )
    for attempt in range(RETRIES + 1):
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[-300:]
            if exc.code in (429, 500, 502, 503, 504) and attempt < RETRIES:
                time.sleep(5 * (attempt + 1))
                continue
            raise RuntimeError(f"Gemini error {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt < RETRIES:
                time.sleep(5 * (attempt + 1))
                continue
            raise RuntimeError(f"Could not reach Gemini: {exc}") from exc


def transcribe_batch(audio, batch, key, script, language):
    """Send one batch to Gemini; returns {segment index: result dict}."""
    parts = [{"text": build_prompt(script, language)}]
    for number, (_index, start, end) in enumerate(batch, start=1):
        parts.append({"text": f"Segment {number}:"})
        parts.append({"inline_data": {
            "mime_type": "audio/wav",
            "data": base64.b64encode(cut_segment(audio, start, end)).decode("ascii"),
        }})
    config = {"temperature": 0, "responseMimeType": "application/json",
              "responseSchema": SCHEMA}
    if "flash" in MODEL:
        config["thinkingConfig"] = {"thinkingBudget": 0}   # not needed; saves cost and time
    reply = _post({"contents": [{"role": "user", "parts": parts}],
                   "generationConfig": config}, key)

    candidates = reply.get("candidates") or []
    text = "".join(part.get("text", "") for part in
                   (candidates[0].get("content", {}).get("parts", []) if candidates else []))
    if not text:
        reason = (candidates[0].get("finishReason") if candidates else None) or \
            reply.get("promptFeedback", {}).get("blockReason") or "empty reply"
        raise RuntimeError(f"Gemini returned no transcription ({reason})")
    items = json.loads(text)

    results = {}
    for item in items:
        number = item.get("id")
        if isinstance(number, int) and 1 <= number <= len(batch):
            results[batch[number - 1][0]] = item
    return results


def transcribe_segments(audio, segments, script="roman", language="Hindi", progress=print):
    """Transcribe every (start, end) segment. Returns one dict per segment:
    {"text", "confidence", "language", "issue"}. Never raises for a failed batch:
    those segments come back with confidence "failed" so they get flagged."""
    if script not in SCRIPTS:
        raise ValueError(f"script must be one of {', '.join(SCRIPTS)}")
    if language != AUTO and language not in LANGUAGES:
        raise ValueError(f"language must be one of {', '.join(LANGUAGES)} or {AUTO}")
    key = api_key()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set (add it to the .env file next to tcr_mark.py)")

    batches = make_batches(segments)
    progress(f"Transcribing {len(segments)} segments ({'auto-detect' if language == AUTO else language}) "
             f"with {MODEL} in {len(batches)} requests...")
    results = {}

    def run(batch):
        try:
            return transcribe_batch(audio, batch, key, script, language), None
        except Exception as exc:   # one bad batch must not lose the whole file
            return {}, f"segments {batch[0][0] + 1}-{batch[-1][0] + 1}: {exc}"

    with ThreadPoolExecutor(max_workers=PARALLEL_REQUESTS) as pool:
        for done, (batch_results, error) in enumerate(pool.map(run, batches), start=1):
            results.update(batch_results)
            if error:
                progress(f"  Transcription failed for {error}")
    out = []
    for index in range(len(segments)):
        item = results.get(index)
        if item is None:
            out.append({"text": "", "confidence": "failed", "language": "",
                        "issue": "no transcription returned"})
        else:
            out.append({"text": " ".join(str(item.get("text", "")).split()),
                        "confidence": item.get("confidence", "low"),
                        "language": item.get("language", ""),
                        "issue": item.get("issue", "")})
    return out
