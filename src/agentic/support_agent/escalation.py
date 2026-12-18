"""Deterministic escalation rules. They run BEFORE any LLM call.

Why rules and not the LLM?
* These are safety requirements: they must be predictable, testable and
  impossible to talk around with a cleverly worded email (prompt injection).
* They cost nothing and add no latency.

The LLM classifier may ADD an escalation (it catches paraphrases the regexes
miss), but it can never REMOVE one raised here. The rules lean towards recall:
a human reading one extra email is cheap; missing a breach is not.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from .models import Email

CRITICAL_PATTERNS: dict[str, list[str]] = {
    "data_loss": [
        r"\bdata loss\b",
        r"\blost (?:all |some |most )?(?:of )?(?:my |our |the )?(?:data|files?|documents?|"
        r"contracts?|photos?|folders?|work)\b",
        r"\b(?:files?|data|documents?|folders?)\b[^.]{0,40}\b(?:are|is|were|was|have|has|got)"
        r"\s+(?:gone|missing|deleted|disappeared|wiped|corrupted)\b",
        r"\b(?:is|are|went) missing\b",
        r"\bwiped\b",
        r"\bcorrupt(?:ed|ion)?\b",
    ],
    "service_outage": [
        r"\boutages?\b",
        r"\bdowntime\b",
        r"\b(?:service|site|app|platform|system|nimbus|server|website)\s+(?:is\s+|was\s+|seems\s+)?"
        r"(?:down|unavailable|unreachable|offline)\b",
        r"\bis (?:it |nimbus |everything )?down\b",
        r"\b5\d\d (?:error|status)\b|\berror 5\d\d\b",
        r"\bnone of (?:our|my|the) (?:\d+ )?(?:users|team|staff|employees)\b[^.]{0,40}\bcan\b",
        r"\b(?:all|every one) of (?:our|my|the) (?:\d+ )?(?:users|team|staff|employees)\b[^.]{0,40}"
        r"\bcan(?:'t|not| not)\b",
    ],
    "security_breach": [
        r"\b(?:security |data )?breach(?:ed)?\b",
        r"\bhack(?:ed|er|ers|ing)?\b",
        r"\bunauthori[sz]ed (?:access|login|logins|user|sign[- ]?in)\b",
        r"\b(?:account|password|credentials?) (?:was |were |has been |have been |is )?"
        r"(?:compromised|stolen|leaked)\b",
        r"\bcompromised\b",
        r"\b(?:data )?leak(?:ed|s)?\b",
        r"\bransomware\b|\bphishing\b|\bmalware\b",
        r"\bsuspicious (?:login|logins|activity|sign[- ]?ins?)\b",
    ],
}
_COMPILED = {k: [re.compile(p, re.IGNORECASE) for p in v] for k, v in CRITICAL_PATTERNS.items()}

REPEAT_CONTACT_LIMIT = 3      # "more than 3 times ..."
REPEAT_CONTACT_WINDOW_DAYS = 7  # "... in 7 days"


@dataclass(frozen=True)
class RuleResult:
    escalate: bool
    reasons: list[str]
    contacts_in_window: int


def detect_critical_signals(text: str) -> dict[str, str]:
    """Return {signal: matched_text} for every critical signal found."""
    found: dict[str, str] = {}
    for signal, patterns in _COMPILED.items():
        for pat in patterns:
            m = pat.search(text)
            if m:
                found[signal] = m.group(0)
                break
    return found


class ContactHistory:
    """Previous contacts per sender. A JSON file here; a CRM/ticketing DB query in production."""

    def __init__(self, contacts: dict[str, list[datetime]] | None = None) -> None:
        self._contacts = {k.lower(): v for k, v in (contacts or {}).items()}

    @classmethod
    def from_json(cls, path: Path) -> ContactHistory:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls({
            sender: [datetime.fromisoformat(ts.replace("Z", "+00:00")) for ts in stamps]
            for sender, stamps in raw.items() if not sender.startswith("_")
        })

    def count_in_window(self, sender: str, now: datetime, days: int) -> int:
        """Contacts in the ``days`` before ``now``, INCLUDING the current email."""
        start = now - timedelta(days=days)
        prior = [t for t in self._contacts.get(sender.lower(), []) if start <= t < now]
        return len(prior) + 1


def evaluate_rules(email: Email, history: ContactHistory) -> RuleResult:
    reasons = [f"{sig}: matched '{snippet}'"
               for sig, snippet in detect_critical_signals(email.text).items()]
    n = history.count_in_window(email.sender, email.received_at, REPEAT_CONTACT_WINDOW_DAYS)
    if n > REPEAT_CONTACT_LIMIT:
        reasons.append(
            f"repeat_contact: {n} contacts in {REPEAT_CONTACT_WINDOW_DAYS} days "
            f"(limit {REPEAT_CONTACT_LIMIT})")
    return RuleResult(escalate=bool(reasons), reasons=reasons, contacts_in_window=n)
