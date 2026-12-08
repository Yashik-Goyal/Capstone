from __future__ import annotations

from dataclasses import asdict, dataclass, field

LOW, MODERATE, HIGH = "Low", "Moderate", "High"


def _score_hr(hr):
    if hr is None:
        return None
    if hr <= 40 or hr >= 131:
        return 3
    if hr >= 111:
        return 2
    if hr <= 50 or hr >= 91:
        return 1
    return 0


def _score_spo2(s):
    if s is None:
        return None
    if s <= 91:
        return 3
    if s <= 93:
        return 2
    if s <= 95:
        return 1
    return 0


def _score_resp(r):
    if r is None:
        return None
    if r <= 8 or r >= 25:
        return 3
    if r >= 21:
        return 2
    if r <= 11:
        return 1
    return 0


def _score_rhythm(burden):
    if burden is None:
        return None
    if burden >= 0.20:
        return 3
    if burden >= 0.10:
        return 2
    if burden >= 0.05:
        return 1
    return 0


BANDS_TEXT = {
    "heart_rate": "0: 51-90 | 1: 41-50 or 91-110 | 2: 111-130 | 3: <=40 or >=131 bpm",
    "spo2": "0: >=96 | 1: 94-95 | 2: 92-93 | 3: <=91 %",
    "respiration_rate": "0: 12-20 | 1: 9-11 | 2: 21-24 | 3: <=8 or >=25 /min",
    "rhythm_burden": "0: <5% | 1: 5-9% | 2: 10-19% | 3: >=20% of beats abnormal",
}


@dataclass
class RiskResult:
    level: str
    total: int
    components: dict
    missing: list = field(default_factory=list)
    reasons: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def score(heart_rate=None, spo2=None, respiration_rate=None, abnormal_burden=None) -> RiskResult:
    parts = {
        "heart_rate": (_score_hr(heart_rate), heart_rate),
        "spo2": (_score_spo2(spo2), spo2),
        "respiration_rate": (_score_resp(respiration_rate), respiration_rate),
        "rhythm_burden": (_score_rhythm(abnormal_burden), abnormal_burden),
    }
    comps, missing, reasons = {}, [], []
    for name, (pts, value) in parts.items():
        if pts is None:
            missing.append(name)
            continue
        comps[name] = {"value": value, "points": pts, "bands": BANDS_TEXT[name]}
        if pts >= 2:
            shown = f"{value:.0%}" if name == "rhythm_burden" else f"{value:.0f}"
            reasons.append(f"{name.replace('_', ' ')} = {shown} scores {pts}")
    total = sum(c["points"] for c in comps.values())
    any_three = any(c["points"] == 3 for c in comps.values())
    if total >= 7:
        level = HIGH
    elif total >= 5 or any_three:
        level = MODERATE
    else:
        level = LOW
    return RiskResult(level=level, total=total, components=comps, missing=missing, reasons=reasons)
