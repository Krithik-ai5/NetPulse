import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Finding:
    line: int
    kind: str
    severity: str
    start: int
    end: int
    preview: str  # masked, never the full value


def luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _card_check(value: str) -> bool:
    digits = re.sub(r"\D", "", value)
    return 13 <= len(digits) <= 19 and luhn_ok(digits)


def _mask(value: str) -> str:
    return value[:2] + "***" + value[-2:] if len(value) > 6 else "***"


# (kind, severity, regex, group holding the sensitive part, optional validator)
# Order matters: earlier patterns win when matches overlap.
PATTERNS = [
    ("GOOGLE_API_KEY", "High", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"), 0, None),
    ("AWS_ACCESS_KEY", "High", re.compile(r"\bAKIA[0-9A-Z]{16}\b"), 0, None),
    ("JWT", "High", re.compile(r"\beyJ[A-Za-z0-9_\-]{5,}\.[A-Za-z0-9_\-]{5,}\.[A-Za-z0-9_\-]{5,}\b"), 0, None),
    ("BEARER_TOKEN", "High", re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]{8,}=*"), 0, None),
    ("SECRET_VALUE", "High", re.compile(
        r"(?i)\b(?:password|passwd|pwd|secret|api[_-]?key|access[_-]?key|token)\b"
        r"\s*[:=]\s*[\"']?([^\s\"',;]+)"), 1, None),
    ("CARD", "High", re.compile(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)"), 0, _card_check),
    ("AADHAAR", "High", re.compile(r"(?<!\d)[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?!\d)"), 0, None),
    ("PAN", "High", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), 0, None),
    ("UPI_ID", "Medium", re.compile(
        r"\b[\w.\-]{2,}@(?:ok(?:hdfcbank|icici|sbi|axis)|ybl|ibl|axl|paytm|upi|apl)\b"), 0, None),
    ("EMAIL", "Medium", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"), 0, None),
    ("PHONE", "Medium", re.compile(r"(?<!\d)(?:\+91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?!\d)"), 0, None),
    ("IP_ADDRESS", "Low", re.compile(
        r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"), 0, None),
]


def scan_text(text: str):
    """Find possible sensitive items. Returns a list of Finding."""
    findings = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        taken = []
        for kind, severity, rx, group, check in PATTERNS:
            for m in rx.finditer(line):
                start, end = m.span(group)
                if check and not check(m.group(group)):
                    continue
                if any(start < t_end and end > t_start for t_start, t_end in taken):
                    continue
                taken.append((start, end))
                findings.append(
                    Finding(lineno, kind, severity, start, end, _mask(line[start:end]))
                )
    findings.sort(key=lambda f: (f.line, f.start))
    return findings


def redact_text(text: str, skip_kinds=()):
    """Replace sensitive items with [REDACTED:KIND]. Returns (clean_text, findings)."""
    findings = scan_text(text)
    lines = text.splitlines()
    for f in sorted(findings, key=lambda f: (f.line, -f.start)):
        if f.kind in skip_kinds:
            continue
        line = lines[f.line - 1]
        lines[f.line - 1] = line[: f.start] + f"[REDACTED:{f.kind}]" + line[f.end :]
    return "\n".join(lines), findings


def privacy_risk(findings) -> str:
    severities = {f.severity for f in findings}
    if "High" in severities:
        return "HIGH"
    if "Medium" in severities:
        return "MEDIUM"
    return "LOW" if findings else "NONE"


def main():
    path = Path(sys.argv[1])
    text = path.read_text(encoding="utf-8", errors="replace")
    redacted, findings = redact_text(text)

    print(f"Scanned {len(text.splitlines())} lines: {len(findings)} possible sensitive items\n")
    print(f"{'line':>4}  {'type':<15} {'severity':<8} preview")
    for f in findings:
        print(f"{f.line:>4}  {f.kind:<15} {f.severity:<8} {f.preview}")
    print("\nBy type:", dict(Counter(f.kind for f in findings)))
    print("Overall privacy risk:", privacy_risk(findings))

    out = Path("reports") / f"{path.stem}.redacted.log"
    out.parent.mkdir(exist_ok=True)
    out.write_text(redacted, encoding="utf-8")
    print("Redacted copy saved to", out)


if __name__ == "__main__":
    main()