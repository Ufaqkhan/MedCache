"""Optional prompt-derived domain prior (paper Sec. 4.3).

The prior scales the reuse threshold, tau_eff = sigma(p) * tau. sigma comes
from a fixed keyword lookup with five groups. Keywords are matched at token
boundaries, ties between groups take the most conservative (smallest) scale,
and a prompt with no match uses sigma = 1, which leaves the prompt-agnostic
controller unchanged. The prior never touches the risk map, the drift
statistic or the guard.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

NEUTRAL_DOMAIN = "neutral"
NEUTRAL_SCALE = 1.0

DOMAIN_GROUPS: dict[str, dict] = {
    "intervention": {
        "scale": 0.70,
        "keywords": (
            "surgery", "surgical", "operating room", "surgeon", "incision", "suturing", "suture",
            "dissection", "resection", "laparoscopic", "instrument", "procedure",
        ),
    },
    "diagnostic_imaging": {
        "scale": 0.85,
        "keywords": (
            "ultrasound", "x-ray", "ct", "mri", "scan", "radiology", "imaging", "echogenic",
            "fluoroscopy", "endoscopic", "endoscopy", "colonoscopy", "nasal cavity", "microscope",
        ),
    },
    "clinical_exam": {
        "scale": 0.95,
        "keywords": (
            "examination", "medical examination", "patient lies", "healthcare professional", "doctor",
            "clinical setting", "treatment session", "palpation", "assessment", "attending to",
        ),
    },
    "rehabilitation": {
        "scale": 1.00,
        "keywords": (
            "physical therapy", "rehabilitation", "therapist", "prosthetic", "exercise", "mobility",
            "crutches", "gait", "stretching",
        ),
    },
    "animation_education": {
        "scale": 1.25,
        "keywords": (
            "animation", "animated", "diagram", "3d illustration", "3d model", "anatomy", "labeled",
            "transparent view", "educational", "teaching",
        ),
    },
}

_PATTERNS = {
    domain: tuple(
        (keyword, re.compile(rf"(?<!\w){re.escape(keyword)}(?!\w)")) for keyword in group["keywords"]
    )
    for domain, group in DOMAIN_GROUPS.items()
}


@dataclass(frozen=True)
class DomainPrior:
    """Result of the keyword lookup for one prompt."""

    domain: str
    scale: float
    keyword_hits: tuple[str, ...] = ()
    scores: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "domain": self.domain,
            "scale": self.scale,
            "keyword_hits": list(self.keyword_hits),
            "scores": dict(self.scores),
        }


def domain_prior(prompt: str | None) -> DomainPrior:
    """Map a prompt to its domain group and threshold scale sigma."""
    text = (prompt or "").lower()
    hits = {
        domain: tuple(keyword for keyword, pattern in patterns if pattern.search(text))
        for domain, patterns in _PATTERNS.items()
    }
    scores = {domain: len(found) for domain, found in hits.items()}
    best = max(scores.values())
    if best == 0:
        return DomainPrior(NEUTRAL_DOMAIN, NEUTRAL_SCALE, (), scores)
    tied = [domain for domain, score in scores.items() if score == best]
    domain = min(tied, key=lambda d: DOMAIN_GROUPS[d]["scale"])
    return DomainPrior(domain, float(DOMAIN_GROUPS[domain]["scale"]), hits[domain], scores)
