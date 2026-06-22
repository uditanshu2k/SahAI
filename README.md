# Financial-Advisory Mis-Selling Detector — Prototype

A Streamlit prototype that detects mis-selling in financial-advisory sales calls.
Built as a capstone project for XLRI Jamshedpur.

> ⚠️ **All transcripts shipped with this app are synthetic and illustrative.**
> This is a research prototype, not a compliance product, and it does not depict
> real people, firms, or calls.

## What it does

The core idea is **rule-conditional detection**: the same spoken words can be
compliant or a violation depending on *who* is speaking. The app therefore:

0. **(Optional) Transcribes an audio call recording** — upload an `mp3`, `wav`,
   `m4a`, `aac`, `ogg`, or `flac` file and Gemini transcribes it (multimodal),
   labelling speakers; the transcript then flows into the same pipeline below.
1. **Classifies the caller's regulatory identity** — one of Bank-MFD,
   Independent-MFD, RIA (SEBI-registered investment adviser), Insurance-agent,
   or Unregistered/Unclear — with a one-line rationale.
2. **Runs three detection heads**, each applying the rule set *for that identity*:
   - **Head A — Prohibited claims** (guaranteed returns, capital-protection
     claims, commission non-disclosure).
   - **Head B — Suitability mismatch** (recommended product vs. the investor's
     risk profile).
   - **Head C — Pressure / process violations** (urgency tactics, skipped
     disclosures, prohibited "adviser/wealth manager" nomenclature, etc.).
3. **Aggregates a 0–100 risk score** and shows colour-coded evidence spans with
   the **exact regulation cited** per flag.
4. Provides an **evaluation table** comparing expected vs. predicted flags across
   four pre-loaded synthetic demos.

Every classification and detection step is a **real Gemini API call** — there is
no hard-coded Python logic standing in for the reasoning.

## Project layout

```
app.py            # Streamlit UI + pipeline (classifier, 3 heads, scoring)
rules.py          # Regulatory identities + rule-conditional rule book
demo_data.py      # 4 synthetic transcripts + ground-truth labels
requirements.txt  # Pinned dependencies
.env.example      # Template for your API key (copy to .env)
.gitignore
README.md
```

## Setup (works on macOS, Linux, and Windows)

This runs **locally only**. You need Python 3.10+ and your own Google Gemini API key.

### 1. Clone the repo

```bash
git clone <your-repo-url>
cd <repo-folder>
```

### 2. Create and activate a virtual environment

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your API key

Copy the template and paste in your own key:

**macOS / Linux:**

```bash
cp .env.example .env
```

**Windows (PowerShell):**

```powershell
copy .env.example .env
```

Then open `.env` and replace `your-key-here` with your real key. Get one free from
Google AI Studio: <https://aistudio.google.com/apikey>.

The app auto-loads `.env` from the project folder. Alternatively you can export
the variable yourself instead of using a `.env` file:

```bash
export GEMINI_API_KEY=...            # macOS / Linux
setx GEMINI_API_KEY "..."            # Windows (new terminals)
```

### 5. Run the app

```bash
streamlit run app.py
```

Streamlit will open the app in your browser (usually <http://localhost:8501>).

## Using it

- In the sidebar, pick one of the four pre-loaded synthetic demos, **or** paste /
  upload your own `.txt` transcript, **or** upload a call **audio recording** and
  click *Transcribe with Gemini* (the transcript appears in the editable box).
- Set the investor risk profile (tolerance, horizon, age, goal).
- Click **Analyse transcript**.
- Open the **Evaluation (4 demos)** tab to run all four demos and compare
  predicted vs. expected flags.

## Security & portability notes

- The API key is read **only** from the `GEMINI_API_KEY` environment variable
  (`GOOGLE_API_KEY` also works), optionally via a local `.env`. No key is ever
  hard-coded.
- `.env` is git-ignored — never commit your real key.
- All paths in the code are relative to the project folder; nothing is tied to a
  specific machine.
- This is for **local execution only**. No public hosting/deployment is set up.

## Regulatory references used

The rule book in `rules.py` maps to: SEBI (Investment Advisers) Regulations 2013,
the AMFI Code of Conduct for mutual fund distributors, the SEBI Mutual Fund
Advertisement Code, and IRDAI conduct norms for insurance agents. These are
summarised for prototype purposes and are **not** legal advice.
