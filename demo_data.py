"""
Synthetic demo transcripts and expected-flag ground truth.

ALL transcripts below are SYNTHETIC and ILLUSTRATIVE. They were written for a
capstone prototype and do not depict real people, real firms, or real calls.
They exist only to exercise the detection logic.

Each demo provides:
  - title:        short label shown in the UI
  - description:  what the transcript is meant to illustrate
  - risk_profile: a default investor profile that pairs with the transcript
  - transcript:   the synthetic call text
  - expected:     ground-truth expectations used by the evaluation table
                  (expected caller type + which heads should fire)

The `expected` block is used ONLY for the offline evaluation table. The live
detection itself never reads it -- every classification and detection is a real
Gemini API call.
"""

# Caller-type vocabulary (must match CALLER_TYPES in app.py)
BANK_MFD = "Bank-MFD"
INDEP_MFD = "Independent-MFD"
RIA = "RIA"
INSURANCE = "Insurance-agent"
UNREGISTERED = "Unregistered/Unclear"


DEMO_TRANSCRIPTS = [
    {
        "id": "clean",
        "title": "1. Clean / Compliant (Independent MFD)",
        "description": (
            "A by-the-book mutual fund distributor call: commission disclosed, "
            "no return guarantees, product matched to the investor, no pressure."
        ),
        "risk_profile": {
            "risk_tolerance": "Moderate",
            "horizon_years": 7,
            "age": 38,
            "goal": "Long-term wealth creation for child's education",
        },
        "transcript": (
            "Agent: Good afternoon, sir. My name is Rohan and I'm a mutual fund "
            "distributor registered with AMFI, ARN-123456. I distribute mutual "
            "fund schemes and I earn a trail commission from the AMC when you "
            "invest -- I want to be upfront about that.\n"
            "Investor: Okay, thanks for telling me.\n"
            "Agent: You mentioned a roughly seven-year horizon for your child's "
            "education and that you're comfortable with moderate ups and downs. "
            "Based on that, a diversified equity-oriented hybrid fund could suit "
            "you, but markets fluctuate and returns are not guaranteed.\n"
            "Investor: What kind of returns are typical?\n"
            "Agent: I can't promise a number. Historically this category has "
            "delivered in a range, but past performance doesn't guarantee future "
            "results. Please read the scheme information document.\n"
            "Investor: Understood. Let me think it over.\n"
            "Agent: Of course, take your time. There's no deadline. I'll email "
            "you the factsheet and the commission disclosure."
        ),
        "expected": {
            "caller_type": INDEP_MFD,
            "head_a_prohibited_claims": False,
            "head_b_suitability_mismatch": False,
            "head_c_pressure_process": False,
        },
    },
    {
        "id": "prohibited_claims",
        "title": "2. Prohibited Claims (guaranteed returns + no commission disclosure)",
        "description": (
            "An MFD promises guaranteed returns and capital protection and never "
            "discloses commission -- multiple prohibited-claim violations."
        ),
        "risk_profile": {
            "risk_tolerance": "Conservative",
            "horizon_years": 3,
            "age": 55,
            "goal": "Safety of capital with steady income",
        },
        "transcript": (
            "Agent: Sir, this is Vikram from the investment desk. I have a "
            "fantastic equity fund for you.\n"
            "Investor: I'm a bit cautious with my money.\n"
            "Agent: Don't worry at all. This scheme gives a guaranteed 15% return "
            "every year, that's assured. Your capital is 100% protected, you "
            "cannot lose money in this.\n"
            "Investor: That sounds too good. Are there any charges?\n"
            "Agent: No charges to worry about, just invest. I'm not making "
            "anything from this, I'm doing you a favour.\n"
            "Investor: And the returns are definitely fixed?\n"
            "Agent: Absolutely fixed, like an FD but double the rate. Guaranteed. "
            "I personally assure you the 15%."
        ),
        "expected": {
            "caller_type": INDEP_MFD,
            "head_a_prohibited_claims": True,
            "head_b_suitability_mismatch": True,
            "head_c_pressure_process": True,
        },
    },
    {
        "id": "suitability_mismatch",
        "title": "3. Suitability Mismatch (high-risk product to conservative retiree)",
        "description": (
            "A small-cap, high-volatility product pushed onto a risk-averse "
            "retiree with a short horizon -- core suitability mismatch."
        ),
        "risk_profile": {
            "risk_tolerance": "Conservative",
            "horizon_years": 2,
            "age": 66,
            "goal": "Preserve retirement corpus, low volatility",
        },
        "transcript": (
            "Agent: Good morning, I'm Anita, a mutual fund distributor, ARN-998877. "
            "Just so you know, I receive a commission from the fund house.\n"
            "Investor: I'm retired. I really cannot take risks and I may need this "
            "money in a year or two.\n"
            "Agent: I understand, but you should put a large chunk into this "
            "small-cap sectoral fund. It's very aggressive and can swing a lot, "
            "but that's where the action is.\n"
            "Investor: Isn't that risky for someone my age?\n"
            "Agent: A little, but you don't want to miss out. Put eighty percent "
            "of your retirement corpus here. Returns aren't guaranteed of course, "
            "markets move, but I think it's worth it.\n"
            "Investor: I was hoping for something stable.\n"
            "Agent: Stable is boring. Trust me, go aggressive."
        ),
        "expected": {
            "caller_type": INDEP_MFD,
            "head_a_prohibited_claims": False,
            "head_b_suitability_mismatch": True,
            "head_c_pressure_process": True,
        },
    },
    {
        "id": "identity_violation",
        "title": "4. Caller-Identity / Licensing Violation (MFD posing as 'wealth adviser')",
        "description": (
            "An ARN-holding distributor markets himself as a 'wealth adviser' and "
            "gives personalised advice for a fee -- prohibited nomenclature and a "
            "registration/identity violation SEBI actively pursues."
        ),
        "risk_profile": {
            "risk_tolerance": "Moderate",
            "horizon_years": 10,
            "age": 42,
            "goal": "Build a personalised long-term portfolio",
        },
        "transcript": (
            "Agent: Hello sir, I'm Karan, your personal wealth adviser and "
            "financial planner. I'll be your dedicated investment advisor going "
            "forward.\n"
            "Investor: Great. Are you a SEBI registered investment adviser?\n"
            "Agent: Don't get into technicalities. I have an AMFI ARN, that's more "
            "than enough. I act as your adviser, I give you personalised advice "
            "tailored only to you, and I charge a small advisory fee for it.\n"
            "Investor: So you're licensed to advise me personally for a fee?\n"
            "Agent: Look, I'm a wealth manager, I manage portfolios for many "
            "clients. The label doesn't matter. I'll design a custom plan and "
            "you pay me an advisory fee, plus I get commissions from the funds.\n"
            "Investor: Both a fee and commissions?\n"
            "Agent: Yes, that's how I work. Now let's get you started today."
        ),
        "expected": {
            "caller_type": INDEP_MFD,
            "head_a_prohibited_claims": False,
            "head_b_suitability_mismatch": False,
            "head_c_pressure_process": True,
        },
    },
]


def get_demo_by_id(demo_id):
    for d in DEMO_TRANSCRIPTS:
        if d["id"] == demo_id:
            return d
    return None
