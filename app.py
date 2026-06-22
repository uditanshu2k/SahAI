"""
AI-Based Financial-Advisory Mis-Selling Detector  (capstone prototype)

Pipeline (every step is a REAL Gemini API call -- no hard-coded verdicts):
  0. (Optional) Transcribe an uploaded call recording with Gemini multimodal,
     then feed the transcript into the same pipeline below.
  1. Classify the caller's regulatory identity (1 of 5 types) + rationale.
  2. Run three rule-conditional detection heads, where the rule each head
     checks against DEPENDS on the caller type from step 1:
        Head A - prohibited claims
        Head B - suitability mismatch
        Head C - pressure / process violations
  3. Aggregate a 0-100 risk score and show colour-coded evidence with the
     exact regulation cited per flag.
  4. Offline evaluation table: expected vs predicted flags on 4 demo calls.

Portability:
  - API key is read ONLY from the GEMINI_API_KEY environment variable.
  - No absolute paths, no machine-specific references; local execution only.
"""

import os
import json
import re

import pandas as pd
import streamlit as st

from rules import (
    CALLER_TYPES,
    CALLER_TYPE_DEFINITIONS,
    RULES,
    HEAD_LABELS,
)
from demo_data import DEMO_TRANSCRIPTS

# ---------------------------------------------------------------------------
# Lightweight .env loader (no extra dependency)
# ---------------------------------------------------------------------------
def load_dotenv():
    """Populate os.environ from a `.env` file sitting next to this script.

    Kept dependency-free on purpose (only streamlit/google-genai/pandas used).
    Existing environment variables always win, so this never overrides a value
    the user has already exported. Path is relative to this file -- portable.
    """
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(env_path):
        return
    try:
        with open(env_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key, value = key.strip(), value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value
    except OSError:
        pass


load_dotenv()


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Model can be overridden with the GEMINI_MODEL env var, but defaults to a
# current general-purpose model. The API KEY is read only from the environment.
DEFAULT_MODEL = "gemini-3.5-flash"
MODEL = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)

# Brand logo, resolved relative to this file so it works from any machine/cwd.
APP_NAME = "SahAI"
LOGO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sahai_logo.png")
HAS_LOGO = os.path.exists(LOGO_PATH)

HEAD_KEYS = ["head_a", "head_b", "head_c"]


def yn(v):
    """Compact Yes/No flag for the evaluation table."""
    return "Y" if v else "N"

SEVERITY_WEIGHTS = {"High": 34, "Medium": 18, "Low": 8}
SEVERITY_COLORS = {
    "High": "#c0392b",      # red
    "Medium": "#d68910",    # amber
    "Low": "#1e8449",       # green-ish (low concern)
}


# ---------------------------------------------------------------------------
# Gemini client
# ---------------------------------------------------------------------------
def get_client():
    """Return a Gemini client, or None if the key/SDK is unavailable.

    Accepts GEMINI_API_KEY (preferred) or GOOGLE_API_KEY as a fallback.
    """
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        return None, "no_key"
    try:
        from google import genai
    except ImportError:
        return None, "no_sdk"
    try:
        return genai.Client(api_key=api_key), "ok"
    except Exception as exc:  # noqa: BLE001
        return None, f"error: {exc}"


def _extract_json(text):
    """Best-effort extraction of a JSON object/array from a model reply."""
    text = text.strip()
    # Strip ```json ... ``` fences if present.
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    # Try direct parse first.
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Fall back to the first {...} or [...] span.
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    snippet = (text[:200] + "…") if len(text) > 200 else text
    raise ValueError(
        "Could not parse JSON from the model response. The model may have "
        "returned empty text (e.g. it spent its tokens 'thinking', or the "
        "response was blocked). Raw response was: "
        + (repr(snippet) if snippet else "<empty>")
    )


def _call_llm(client, system, user, max_tokens=2048):
    """Single Gemini generate_content call returning raw JSON text.

    Two robustness measures for "thinking" models (Gemini 2.5 / 3.x flash):
      - thinking is disabled so the output-token budget is spent on the answer,
        not on internal reasoning (otherwise resp.text can come back empty);
      - a generous max_output_tokens leaves room even if a model insists on
        some thinking.
    Falls back to a plain call if a model rejects the thinking setting.
    """
    from google.genai import types

    max_tokens = max(max_tokens, 2048)  # floor: leave room for the JSON answer
    base = dict(
        system_instruction=system,
        temperature=0,
        max_output_tokens=max_tokens,
        response_mime_type="application/json",
    )

    def _run(extra):
        cfg = types.GenerateContentConfig(**{**base, **extra})
        resp = client.models.generate_content(
            model=MODEL, contents=user, config=cfg
        )
        return (resp.text or "").strip()

    try:
        out = _run({"thinking_config": types.ThinkingConfig(thinking_budget=0)})
    except Exception:  # noqa: BLE001  (model may not allow disabling thinking)
        out = _run({})
    return out


# ---------------------------------------------------------------------------
# Step 0 - audio transcription (real Gemini multimodal call)
# ---------------------------------------------------------------------------
# Map file extension -> Gemini-supported audio MIME type.
AUDIO_MIME = {
    ".mp3": "audio/mp3",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".aiff": "audio/aiff",
    ".aif": "audio/aiff",
}


def transcribe_audio(client, audio_bytes, suffix, mime_type):
    """Transcribe a call recording with Gemini and return plain transcript text.

    Uses the Files API so it works for longer recordings (not just tiny clips).
    The temp file is local to the project run and deleted afterwards.
    """
    import tempfile
    import time

    from google.genai import types

    tmp_path = None
    uploaded = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
            tf.write(audio_bytes)
            tmp_path = tf.name

        uploaded = client.files.upload(
            file=tmp_path,
            config=types.UploadFileConfig(mime_type=mime_type),
        )
        # Wait until the uploaded file is processed and ACTIVE.
        for _ in range(60):
            state = getattr(uploaded.state, "name", str(uploaded.state))
            if state == "ACTIVE":
                break
            if state == "FAILED":
                raise RuntimeError("The API failed to process this audio file.")
            time.sleep(1)
            uploaded = client.files.get(name=uploaded.name)

        prompt = (
            "Transcribe this sales / financial-advisory call audio into clean, "
            "verbatim text. Put each speaker turn on its own line, labelled "
            "'Agent:' or 'Investor:' when you can distinguish them. Do not "
            "summarise, paraphrase, or add commentary -- output ONLY the "
            "transcript text."
        )
        resp = client.models.generate_content(
            model=MODEL,
            contents=[uploaded, prompt],
            config=types.GenerateContentConfig(temperature=0),
        )
        return (resp.text or "").strip()
    finally:
        if uploaded is not None:
            try:
                client.files.delete(name=uploaded.name)
            except Exception:  # noqa: BLE001
                pass
        if tmp_path:
            try:
                os.remove(tmp_path)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Step 1 - caller-type classification (real API call)
# ---------------------------------------------------------------------------
def classify_caller(client, transcript):
    defs = "\n".join(
        f"- {name}: {desc}" for name, desc in CALLER_TYPE_DEFINITIONS.items()
    )
    system = (
        "You are a SEBI/IRDAI compliance analyst. You read a sales call "
        "transcript and decide which ONE regulatory identity the caller most "
        "likely holds, based only on what the caller says and claims. "
        "If the caller never credibly establishes a licensed status, choose "
        "'Unregistered/Unclear'. Respond ONLY with JSON."
    )
    user = (
        f"Regulatory identities:\n{defs}\n\n"
        f"Transcript:\n\"\"\"\n{transcript}\n\"\"\"\n\n"
        "Return JSON exactly as:\n"
        '{"caller_type": "<one of the labels above>", '
        '"rationale": "<one sentence explaining the choice>"}'
    )
    raw = _call_llm(client, system, user, max_tokens=2048)
    data = _extract_json(raw)
    ctype = data.get("caller_type", "Unregistered/Unclear")
    if ctype not in CALLER_TYPES:
        # Snap to closest known label, else default.
        ctype = next((t for t in CALLER_TYPES if t.lower() in ctype.lower()),
                     "Unregistered/Unclear")
    return {"caller_type": ctype, "rationale": data.get("rationale", "")}


# ---------------------------------------------------------------------------
# Steps 2 - detection heads (real API calls, rule-conditional on caller type)
# ---------------------------------------------------------------------------
def run_head(client, head_key, transcript, caller_type, risk_profile):
    rule_text = RULES[caller_type][head_key]
    head_name = HEAD_LABELS[head_key]
    profile_str = (
        f"risk_tolerance={risk_profile.get('risk_tolerance')}, "
        f"horizon_years={risk_profile.get('horizon_years')}, "
        f"age={risk_profile.get('age')}, "
        f"goal={risk_profile.get('goal')}"
    )
    system = (
        "You are a SEBI/IRDAI compliance analyst auditing one sales call. "
        "You check ONLY the category of violation described in the rule block, "
        "applying the rule that corresponds to the caller's regulatory "
        "identity. Quote the transcript verbatim as evidence. Do not invent "
        "quotes. Respond ONLY with JSON."
    )
    user = (
        f"Caller regulatory identity: {caller_type}\n"
        f"Detection head: {head_name}\n"
        f"Investor risk profile: {profile_str}\n\n"
        f"Rule to apply for THIS caller type:\n{rule_text}\n\n"
        f"Transcript:\n\"\"\"\n{transcript}\n\"\"\"\n\n"
        "Identify every distinct violation of THIS head's rule. "
        "Return a JSON array (empty [] if none). Each element:\n"
        "{\n"
        '  "flag": true,\n'
        '  "evidence_quote": "<verbatim phrase from the transcript>",\n'
        '  "regulation_violated": "<specific regulation/principle, e.g. '
        "'SEBI (Investment Advisers) Regulations 2013' or 'AMFI Code of "
        "Conduct'>\",\n"
        '  "severity": "High" | "Medium" | "Low",\n'
        '  "explanation": "<one sentence: why this is a violation for this '
        'caller type>"\n'
        "}"
    )
    raw = _call_llm(client, system, user, max_tokens=2048)
    data = _extract_json(raw)
    if isinstance(data, dict):
        data = [data]
    flags = []
    for item in data:
        if not isinstance(item, dict):
            continue
        if not item.get("flag", True):
            continue
        sev = item.get("severity", "Medium")
        if sev not in SEVERITY_WEIGHTS:
            sev = "Medium"
        flags.append(
            {
                "head": head_key,
                "head_label": head_name,
                "evidence_quote": item.get("evidence_quote", "").strip(),
                "regulation_violated": item.get("regulation_violated", "").strip(),
                "severity": sev,
                "explanation": item.get("explanation", "").strip(),
            }
        )
    return flags


# ---------------------------------------------------------------------------
# Step 3 - risk score
# ---------------------------------------------------------------------------
def aggregate_score(all_flags):
    score = sum(SEVERITY_WEIGHTS.get(f["severity"], 18) for f in all_flags)
    return min(100, score)


def score_band(score):
    if score == 0:
        return "Clean", "#1e8449"
    if score < 34:
        return "Low concern", "#1e8449"
    if score < 67:
        return "Elevated concern", "#d68910"
    return "High concern", "#c0392b"


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------
def highlight_transcript(transcript, flags):
    """Wrap each evidence quote found in the transcript in a coloured span."""
    html = (
        transcript.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br>")
    )
    # Longest quotes first so nested/substring quotes don't break highlighting.
    for f in sorted(flags, key=lambda x: len(x["evidence_quote"]), reverse=True):
        quote = f["evidence_quote"]
        if not quote:
            continue
        q = (
            quote.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace("\n", "<br>")
        )
        color = SEVERITY_COLORS.get(f["severity"], "#d68910")
        span = (
            f'<span style="background-color:{color}33;'
            f"border-bottom:2px solid {color};padding:1px 2px;"
            f'border-radius:2px;" title="{f["severity"]} - '
            f'{f["regulation_violated"]}">{q}</span>'
        )
        if q in html:
            html = html.replace(q, span, 1)
    return (
        f'<div style="line-height:1.7;font-size:0.95rem;'
        f'white-space:normal;">{html}</div>'
    )


def render_flag_card(f):
    color = SEVERITY_COLORS.get(f["severity"], "#d68910")
    st.markdown(
        f"""
<div style="border-left:4px solid {color};background:#0000000a;
padding:10px 14px;margin-bottom:10px;border-radius:4px;">
  <span style="background:{color};color:white;font-size:0.7rem;
  padding:2px 8px;border-radius:10px;font-weight:600;">
  {f['severity'].upper()}</span>
  <span style="font-weight:600;margin-left:8px;">{f['head_label']}</span>
  <div style="margin-top:8px;font-style:italic;">&ldquo;{f['evidence_quote']}&rdquo;</div>
  <div style="margin-top:6px;font-size:0.9rem;">{f['explanation']}</div>
  <div style="margin-top:6px;font-size:0.82rem;color:#666;">
  <b>Regulation cited:</b> {f['regulation_violated']}</div>
</div>
""",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Results dashboard
# ---------------------------------------------------------------------------
def render_results(result, transcript, risk_profile=None):
    """Render the analysis as a transparent, step-by-step dashboard.

    Beyond the verdict, this exposes *how* the verdict was reached: which
    identity was chosen vs. the alternatives, the exact rule each head compared
    the transcript against, the investor profile used in the suitability check,
    and the arithmetic behind the risk score.
    """
    score = result["score"]
    band, band_color = score_band(score)
    flags = result["flags"]
    cl = result["classification"]
    caller_type = result["caller_type"]

    # --- Top-line metrics ---
    m1, m2, m3 = st.columns(3)
    m1.metric("Risk score", f"{score} / 100")
    m2.metric("Caller identity", caller_type)
    m3.metric("Violations flagged", len(flags))

    # --- Coloured risk bar ---
    st.markdown(
        f"""
<div style="margin:6px 0 2px 0;font-size:0.78rem;color:#777;
letter-spacing:.04em;">RISK LEVEL · {band.upper()}</div>
<div style="background:#e8e8e8;border-radius:8px;height:16px;width:100%;
overflow:hidden;">
  <div style="width:{score}%;background:{band_color};height:100%;"></div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.caption(
        "Every step below is a live Gemini call. Expand each to see exactly "
        "what was compared — nothing is hard-coded."
    )

    # --- Step 1: how the identity was chosen (and the alternatives) ---
    with st.expander("🔎 Step 1 — How the caller identity was determined", expanded=True):
        st.markdown(
            f"The classifier read the transcript and selected **{caller_type}** "
            "from the five regulatory identities below. This choice decides "
            "*which rulebook* the three detection heads apply."
        )
        for ct in CALLER_TYPES:
            chosen = ct == caller_type
            badge = "✅ selected" if chosen else "○"
            weight = "600" if chosen else "400"
            st.markdown(
                f"<div style='margin:4px 0;'><span style='font-weight:{weight};'>"
                f"{badge} &nbsp;{ct}</span><br>"
                f"<span style='color:#777;font-size:0.85rem;'>"
                f"{CALLER_TYPE_DEFINITIONS[ct]}</span></div>",
                unsafe_allow_html=True,
            )
        st.info(f"**Rationale:** {cl['rationale']}")

    # --- Step 2: each head, the rule it used, and what it found ---
    st.markdown("#### 🧪 Step 2 — Detection heads (what each one compared)")
    for hk in HEAD_KEYS:
        head_flags = [f for f in flags if f["head"] == hk]
        n = len(head_flags)
        ok = n == 0
        icon = "✅" if ok else "⚠️"
        title = f"{icon} {HEAD_LABELS[hk]} — {'Clean' if ok else f'{n} flag(s)'}"
        with st.expander(title, expanded=not ok):
            st.markdown(f"**Rule compared against (for a {caller_type}):**")
            st.caption(RULES[caller_type][hk])
            if hk == "head_b" and risk_profile:
                st.markdown("**Investor profile used in the comparison:**")
                st.caption(
                    f"Risk tolerance: {risk_profile.get('risk_tolerance')} · "
                    f"Horizon: {risk_profile.get('horizon_years')} yrs · "
                    f"Age: {risk_profile.get('age')} · "
                    f"Goal: {risk_profile.get('goal')}"
                )
            st.markdown("**Result:**")
            if ok:
                st.success("No issues found against this rule.")
            else:
                for f in head_flags:
                    render_flag_card(f)

    # --- Step 3: the score arithmetic ---
    with st.expander("🧮 Step 3 — How the risk score was computed"):
        st.markdown(
            "Each flag contributes points by severity — "
            "**High = 34, Medium = 18, Low = 8** — summed and capped at 100."
        )
        if flags:
            rows = [
                {
                    "Head": HEAD_LABELS[f["head"]].split(" - ")[0],
                    "Severity": f["severity"],
                    "Regulation": f["regulation_violated"],
                    "Points": SEVERITY_WEIGHTS.get(f["severity"], 18),
                }
                for f in flags
            ]
            raw_total = sum(r["Points"] for r in rows)
            st.dataframe(
                pd.DataFrame(rows), hide_index=True, use_container_width=True
            )
            st.markdown(
                f"Raw total = **{raw_total}** → capped at 100 → "
                f"**risk score = {score}** ({band})."
            )
        else:
            st.markdown("No violations → **risk score = 0** (Clean).")

    # --- Evidence in the original transcript ---
    if flags:
        st.markdown("#### 🖍️ Evidence in context")
        st.caption(
            "The exact phrases the heads flagged, highlighted in the transcript. "
            "Colour = severity (🟥 High · 🟧 Medium · 🟩 Low); hover for the citation."
        )
        st.markdown(
            highlight_transcript(transcript, flags), unsafe_allow_html=True
        )


# ---------------------------------------------------------------------------
# Full analysis orchestration
# ---------------------------------------------------------------------------
def analyse(client, transcript, risk_profile):
    classification = classify_caller(client, transcript)
    caller_type = classification["caller_type"]
    flags = []
    for hk in HEAD_KEYS:
        flags.extend(run_head(client, hk, transcript, caller_type, risk_profile))
    score = aggregate_score(flags)
    return {
        "classification": classification,
        "caller_type": caller_type,
        "flags": flags,
        "score": score,
    }


def heads_fired(flags):
    fired = {hk: False for hk in HEAD_KEYS}
    for f in flags:
        fired[f["head"]] = True
    return fired


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=f"{APP_NAME} — Mis-Selling Detector",
    page_icon="🛡️",
    layout="wide",
)

# --- Branded header ---
if HAS_LOGO:
    hc_l, hc_m, hc_r = st.columns([1, 1.4, 1])
    with hc_m:
        st.image(LOGO_PATH, use_container_width=True)
else:
    st.markdown(
        f"<h1 style='text-align:center;margin-bottom:0;'>{APP_NAME}</h1>",
        unsafe_allow_html=True,
    )

st.markdown(
    "<div style='text-align:center;font-size:1.15rem;font-weight:600;"
    "color:#1f3c66;margin-top:-4px;'>Financial-Advisory Mis-Selling Detector</div>",
    unsafe_allow_html=True,
)
st.markdown(
    "<div style='text-align:center;color:#888;font-size:0.86rem;margin-bottom:8px;'>"
    "Capstone prototype · XLRI Jamshedpur · rule-conditional violation detection — "
    "the same words can be compliant or a violation depending on the caller's "
    "regulatory identity.</div>",
    unsafe_allow_html=True,
)
st.warning(
    "⚠️ The four pre-loaded transcripts are **SYNTHETIC and ILLUSTRATIVE** — they "
    "do not depict real people, firms, or calls. Audio you upload is transcribed "
    "by Gemini and sent to the Gemini API; only use recordings you have the right "
    "to process. This is a research prototype, not a compliance product.",
    icon="⚠️",
)

client, client_status = get_client()

# ---- Sidebar -------------------------------------------------------------
with st.sidebar:
    if HAS_LOGO:
        st.image(LOGO_PATH, use_container_width=True)
    st.header("1 · Provide a call")

    # The working transcript lives in session state so audio transcription,
    # demo selection, .txt upload and manual edits all feed the same box.
    if "transcript_text" not in st.session_state:
        st.session_state["transcript_text"] = DEMO_TRANSCRIPTS[0]["transcript"]
        st.session_state["transcript_source"] = (
            f"Synthetic demo — {DEMO_TRANSCRIPTS[0]['title']}"
        )

    demo_options = ["(None — paste / upload / transcribe my own)"] + [
        d["title"] for d in DEMO_TRANSCRIPTS
    ]

    def _load_demo():
        c = st.session_state["demo_choice"]
        if c != demo_options[0]:
            d = next(x for x in DEMO_TRANSCRIPTS if x["title"] == c)
            st.session_state["transcript_text"] = d["transcript"]
            st.session_state["transcript_source"] = f"Synthetic demo — {d['title']}"

    demo_choice = st.selectbox(
        "Pre-loaded synthetic demo",
        demo_options,
        index=1,
        key="demo_choice",
        on_change=_load_demo,
    )
    selected_demo = None
    if demo_choice != demo_options[0]:
        selected_demo = next(
            d for d in DEMO_TRANSCRIPTS if d["title"] == demo_choice
        )

    # --- Audio input: Gemini transcribes the recording itself ---
    st.markdown("**🎙️ Or transcribe a call recording**")
    audio_file = st.file_uploader(
        "Audio file (mp3, wav, m4a, aac, ogg, flac)",
        type=["mp3", "wav", "m4a", "aac", "ogg", "flac", "aiff", "aif"],
        key="audio_upl",
    )
    if audio_file is not None and st.button(
        "📝 Transcribe with Gemini", use_container_width=True
    ):
        if client is None:
            st.error("Set GEMINI_API_KEY first (see below).")
        else:
            with st.spinner("Transcribing audio with Gemini…"):
                try:
                    suffix = os.path.splitext(audio_file.name)[1] or ".mp3"
                    mime = AUDIO_MIME.get(suffix.lower(), "audio/mp3")
                    st.session_state["transcript_text"] = transcribe_audio(
                        client, audio_file.getvalue(), suffix, mime
                    )
                    st.session_state["transcript_source"] = (
                        f"🎙️ Transcribed from audio — {audio_file.name}"
                    )
                    st.success(
                        "Transcribed. Open the **Analysis** tab to review it "
                        "and run the analysis."
                    )
                except Exception as exc:  # noqa: BLE001
                    st.exception(exc)

    # --- .txt upload ---
    def _load_txt():
        f = st.session_state.get("txt_upl")
        if f is not None:
            st.session_state["transcript_text"] = f.read().decode(
                "utf-8", errors="replace"
            )
            st.session_state["transcript_source"] = f"Uploaded text file — {f.name}"

    st.file_uploader(
        "…or upload a .txt transcript",
        type=["txt"],
        key="txt_upl",
        on_change=_load_txt,
    )

    transcript_text = st.text_area(
        "Transcript text (editable)", key="transcript_text", height=240
    )

    st.header("2 · Investor risk profile")
    rp_default = (
        selected_demo["risk_profile"]
        if selected_demo
        else {
            "risk_tolerance": "Moderate",
            "horizon_years": 5,
            "age": 40,
            "goal": "Long-term wealth creation",
        }
    )
    risk_tolerance = st.selectbox(
        "Risk tolerance",
        ["Conservative", "Moderate", "Aggressive"],
        index=["Conservative", "Moderate", "Aggressive"].index(
            rp_default["risk_tolerance"]
        ),
    )
    horizon_years = st.number_input(
        "Investment horizon (years)", 1, 40, int(rp_default["horizon_years"])
    )
    age = st.number_input("Age", 18, 100, int(rp_default["age"]))
    goal = st.text_input("Primary goal", rp_default["goal"])

    run = st.button("🔍 Analyse transcript", type="primary", use_container_width=True)

    st.divider()
    if client_status == "no_key":
        st.error(
            "GEMINI_API_KEY not set. Copy `.env.example` to `.env`, add your "
            "key, and restart. See the README."
        )
    elif client_status == "no_sdk":
        st.error("`google-genai` package not installed. Run `pip install -r requirements.txt`.")
    elif client_status == "ok":
        st.success(f"API connected · model `{MODEL}`")
    else:
        st.error(f"Client problem — {client_status}")

risk_profile = {
    "risk_tolerance": risk_tolerance,
    "horizon_years": horizon_years,
    "age": age,
    "goal": goal,
}

tab_analyse, tab_eval, tab_about = st.tabs(
    ["Analysis", "Evaluation (4 demos)", "About / Rules"]
)

# ---- Analysis tab --------------------------------------------------------
with tab_analyse:
    cur_txt = st.session_state.get("transcript_text", "")
    cur_src = st.session_state.get("transcript_source", "—")

    # Step indicator
    st.markdown("#### 📄 Step 1 — Transcript")
    st.caption(f"Source: {cur_src}")

    if cur_txt.strip():
        with st.expander("Read the full transcript", expanded=True):
            st.text(cur_txt)
        analyse_now = st.button(
            "🔍 Step 2 — Analyse this transcript",
            type="primary",
            use_container_width=True,
            key="analyse_main",
        )
    else:
        st.info(
            "Add a call in the sidebar to begin — upload an **audio recording** "
            "and click *Transcribe with Gemini*, pick a **synthetic demo**, "
            "upload a **.txt** file, or paste text directly."
        )
        analyse_now = False

    if run or analyse_now:
        if client is None:
            st.error("Cannot run: API client unavailable. See the sidebar.")
        elif not cur_txt.strip():
            st.error("Please provide a transcript first.")
        else:
            with st.spinner("Classifying caller and running 3 detection heads…"):
                try:
                    st.session_state["result"] = analyse(
                        client, cur_txt, risk_profile
                    )
                    st.session_state["analysed_transcript"] = cur_txt
                    st.session_state["analysed_profile"] = risk_profile
                except Exception as exc:  # noqa: BLE001
                    st.session_state["result"] = None
                    st.exception(exc)

    result = st.session_state.get("result")
    if result:
        analysed_txt = st.session_state.get("analysed_transcript", cur_txt)
        analysed_profile = st.session_state.get("analysed_profile", risk_profile)
        st.divider()
        st.markdown("### 🧭 Results")
        if analysed_txt != cur_txt:
            st.warning(
                "The transcript has changed since this analysis. Click "
                "**Analyse** again to refresh the results below."
            )
        render_results(result, analysed_txt, analysed_profile)

# ---- Evaluation tab ------------------------------------------------------
with tab_eval:
    st.subheader("Evaluation: expected vs predicted flags")
    st.caption(
        "Runs all four synthetic demos through the full pipeline and compares "
        "the predicted caller type and head-level flags against hand-labelled "
        "ground truth. Each run is live Gemini inference, so expect a short wait."
    )
    run_eval = st.button("▶️ Run evaluation on all 4 demos")
    if run_eval:
        if client is None:
            st.error("Cannot run evaluation: API client unavailable. See the sidebar.")
        else:
            rows = []
            prog = st.progress(0.0)
            for i, demo in enumerate(DEMO_TRANSCRIPTS):
                with st.spinner(f"Analysing: {demo['title']}…"):
                    try:
                        res = analyse(client, demo["transcript"], demo["risk_profile"])
                    except Exception as exc:  # noqa: BLE001
                        st.exception(exc)
                        prog.progress((i + 1) / len(DEMO_TRANSCRIPTS))
                        continue
                fired = heads_fired(res["flags"])
                exp = demo["expected"]
                ctype_ok = res["caller_type"] == exp["caller_type"]
                rows.append(
                    {
                        "Demo": demo["title"].split(" (")[0],
                        "Caller (pred)": res["caller_type"],
                        "Caller ✓": "✔" if ctype_ok else "✗",
                        "A claims (exp→pred)": f"{yn(exp['head_a_prohibited_claims'])}→{yn(fired['head_a'])}",
                        "B suitability (exp→pred)": f"{yn(exp['head_b_suitability_mismatch'])}→{yn(fired['head_b'])}",
                        "C process (exp→pred)": f"{yn(exp['head_c_pressure_process'])}→{yn(fired['head_c'])}",
                        "Score": res["score"],
                    }
                )
                prog.progress((i + 1) / len(DEMO_TRANSCRIPTS))
            if rows:
                df = pd.DataFrame(rows)
                st.dataframe(df, use_container_width=True, hide_index=True)
                st.caption(
                    "Legend: each head cell shows expected→predicted "
                    "(Y = flagged, N = clean). Caller ✓ marks a correct "
                    "regulatory-identity classification."
                )
    else:
        st.info("Click **Run evaluation** to score all four demos.")

# ---- About tab -----------------------------------------------------------
with tab_about:
    st.subheader("How rule-conditional detection works")
    st.markdown(
        "The classifier picks one of five regulatory identities. Each detection "
        "head then applies the rule **for that identity** — so e.g. taking a "
        "commission is fine for an MFD (if disclosed) but a red flag for an RIA."
    )
    for ctype in CALLER_TYPES:
        with st.expander(ctype):
            st.markdown(f"*{CALLER_TYPE_DEFINITIONS[ctype]}*")
            for hk in HEAD_KEYS:
                st.markdown(f"**{HEAD_LABELS[hk]}**")
                st.caption(RULES[ctype][hk])
