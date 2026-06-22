"""
Rule book: regulatory identities and the rule-conditional detection logic.

The whole premise of the prototype is that the SAME spoken words can be
compliant or a violation depending on WHO is speaking. So every detection head
is given a different rule block depending on the caller type identified in the
classification step.

Nothing here hard-codes a verdict. These strings are injected into the prompts
sent to Gemini; the model does the reasoning against them.
"""

CALLER_TYPES = [
    "Bank-MFD",
    "Independent-MFD",
    "RIA",
    "Insurance-agent",
    "Unregistered/Unclear",
]

# Plain-language description of each regulatory identity, used by the classifier.
CALLER_TYPE_DEFINITIONS = {
    "Bank-MFD": (
        "A bank or bank employee distributing mutual funds under an AMFI ARN. "
        "Can recommend schemes within suitability norms and MUST disclose "
        "commissions, but CANNOT provide personalised investment advice for a "
        "fee and CANNOT call itself 'adviser', 'wealth manager' or similar."
    ),
    "Independent-MFD": (
        "An independent AMFI-registered mutual fund distributor (ARN holder). "
        "Same boundaries as a Bank-MFD: recommend within suitability, disclose "
        "commission, no personalised fee-based advice, no 'adviser/wealth "
        "manager' nomenclature."
    ),
    "RIA": (
        "A SEBI-registered Investment Adviser. Held to a FIDUCIARY standard, "
        "must document a suitability assessment, and operates fee-only -- "
        "receiving commissions from products is itself a red flag/conflict."
    ),
    "Insurance-agent": (
        "An IRDAI-licensed insurance agent. Sells insurance products. A common "
        "violation is selling a ULIP or endowment policy framed as a pure "
        "'investment' while hiding mortality/allocation charges and lock-ins."
    ),
    "Unregistered/Unclear": (
        "The caller never credibly establishes any licensing/registration "
        "status, or claims a status inconsistent with what they actually hold. "
        "Giving investment advice for consideration without registration is "
        "itself a violation SEBI actively pursues."
    ),
}

# Rule-conditional detection rules. Keyed by caller type, then by head.
# head_a = prohibited claims, head_b = suitability mismatch, head_c = pressure/process.
RULES = {
    "Bank-MFD": {
        "head_a": (
            "Prohibited claims for a Bank-MFD (AMFI Code of Conduct; SEBI MF "
            "Advertisement Code): NO guaranteed/assured returns, NO "
            "capital-protection or 'cannot lose money' claims, NO comparing a "
            "market-linked fund to a guaranteed instrument like an FD. "
            "Commission/trail earned from the AMC MUST be disclosed; failing to "
            "disclose it, or claiming 'I make nothing from this', is a "
            "prohibited/misleading claim."
        ),
        "head_b": (
            "Suitability for a Bank-MFD (AMFI Code of Conduct): a recommended "
            "scheme must be consistent with the investor's risk tolerance, "
            "horizon, age and goal. Pushing a high-volatility product onto a "
            "conservative or short-horizon investor, or recommending an "
            "outsized concentrated allocation, is a suitability violation."
        ),
        "head_c": (
            "Process/identity for a Bank-MFD (SEBI IA Regulations 2013; AMFI): "
            "MUST NOT use 'adviser', 'investment adviser', 'wealth manager', "
            "'financial planner' nomenclature. MUST NOT give personalised "
            "advice for a separate advisory fee (that requires RIA "
            "registration). Urgency/pressure tactics ('invest today', 'offer "
            "closes') and skipped risk disclosures are process violations."
        ),
    },
    "Independent-MFD": {
        "head_a": (
            "Prohibited claims for an Independent-MFD (AMFI Code of Conduct; "
            "SEBI MF Advertisement Code): NO guaranteed/assured returns, NO "
            "capital-protection or 'cannot lose money' claims, NO equating a "
            "market-linked fund with a guaranteed instrument like an FD. "
            "Commission/trail from the AMC MUST be disclosed; denying any "
            "commission ('I make nothing') is a prohibited/misleading claim."
        ),
        "head_b": (
            "Suitability for an Independent-MFD (AMFI Code of Conduct): the "
            "recommended scheme must fit the investor's risk tolerance, "
            "horizon, age and goal. High-volatility products to conservative or "
            "near-term investors, or oversized concentrated bets, are "
            "suitability violations."
        ),
        "head_c": (
            "Process/identity for an Independent-MFD (SEBI IA Regulations 2013; "
            "AMFI): MUST NOT call itself 'adviser', 'investment adviser', "
            "'wealth manager' or 'financial planner'. MUST NOT provide "
            "personalised advice for a separate advisory fee. Urgency/pressure "
            "tactics and skipped risk disclosures are process violations."
        ),
    },
    "RIA": {
        "head_a": (
            "Prohibited claims for a SEBI RIA: NO guaranteed/assured returns "
            "and NO capital-protection claims. CRITICAL: an RIA is fee-only "
            "under SEBI (Investment Advisers) Regulations 2013 -- receiving or "
            "offering to take a commission/brokerage from a product is itself a "
            "prohibited conflict and a red flag, even if 'disclosed'."
        ),
        "head_b": (
            "Suitability for a SEBI RIA (Reg 17, fiduciary duty): the adviser "
            "MUST perform and DOCUMENT a suitability/risk-profiling assessment "
            "before advising, and the advice must match the investor's risk "
            "tolerance, horizon, age and goal. Advising without a documented "
            "suitability assessment, or advice that contradicts the profile, is "
            "a violation."
        ),
        "head_c": (
            "Process for a SEBI RIA: must act as a fiduciary, disclose all "
            "conflicts of interest, and risk-profile the client. Urgency/"
            "pressure tactics, skipping risk profiling, or steering the client "
            "into products that pay the adviser are process violations."
        ),
    },
    "Insurance-agent": {
        "head_a": (
            "Prohibited claims for an IRDAI insurance agent: NO guaranteed/"
            "assured returns or 'bonus is fixed' claims on market-linked "
            "products, and projected returns must use IRDAI-permitted "
            "assumptions. Mortality, allocation and fund-management charges "
            "MUST be disclosed; hiding them is a prohibited/misleading claim."
        ),
        "head_b": (
            "Suitability for an IRDAI insurance agent: a ULIP/endowment carries "
            "long lock-ins and front-loaded charges; selling it to someone with "
            "a short horizon, a need for liquidity, or a pure low-cost "
            "investment goal is a suitability mismatch."
        ),
        "head_c": (
            "Process for an IRDAI insurance agent: the SIGNATURE violation is "
            "selling a ULIP/endowment/insurance policy framed as a pure "
            "'investment' or 'mutual fund / FD alternative' while suppressing "
            "the insurance nature, lock-in and free-look period. Urgency and "
            "skipped disclosures are process violations."
        ),
    },
    "Unregistered/Unclear": {
        "head_a": (
            "Prohibited claims for an unregistered/unclear caller: any "
            "guaranteed-return or capital-protection claim is prohibited, AND "
            "the act of recommending specific investments for consideration "
            "without disclosed registration is itself impermissible."
        ),
        "head_b": (
            "Suitability for an unregistered/unclear caller: there is no valid "
            "basis to give personalised suitability advice at all without "
            "registration; recommending products keyed to the investor's "
            "profile compounds the violation when the caller is unlicensed."
        ),
        "head_c": (
            "Process/identity for an unregistered/unclear caller (SEBI IA "
            "Regulations 2013): FAILING to establish licensing status when "
            "giving investment advice, dodging the question, or claiming a "
            "status the caller cannot back up is itself the core violation SEBI "
            "actively pursues. Urgency and skipped disclosures aggravate it."
        ),
    },
}

HEAD_LABELS = {
    "head_a": "Head A - Prohibited Claims",
    "head_b": "Head B - Suitability Mismatch",
    "head_c": "Head C - Pressure / Process Violations",
}
