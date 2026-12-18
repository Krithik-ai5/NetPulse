import os
import time

import joblib
import pandas as pd
from dotenv import load_dotenv

from privacy_audit import privacy_risk, redact_text

load_dotenv()

SYSTEM_PROMPT = """You are a network security assistant inside a tool called NetPulse.
You explain findings to students and non-experts in plain English.
Rules:
- Use ONLY the evidence provided. Do not invent causes, applications or data contents.
- Network metadata cannot show what data was sent. Never say data was stolen or leaked.
  Use words like "may", "could" and "worth checking".
- Mention once that the result comes from machine-learning models that can be wrong.
- If the risk level is Medium, stress that the finding is uncertain and may be a false alarm.
- Do not suggest alternative causes (timeouts, misconfiguration, normal behavior) unless they appear in the evidence.
- Write 3 to 4 short sentences, then one final line starting with "Suggested check:".
- Do not repeat any personal data."""


def _human_bytes(n) -> str:
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def build_evidence(features: pd.Series, assessment: pd.Series) -> dict:
    """Evidence about one flow. No IP addresses and no raw text."""
    return {
        "risk_level": assessment["risk"],
        "model_prediction": assessment["predicted"],
        "model_confidence": f"{assessment['confidence']:.0%}",
        "detection_reason": assessment["reason"],
        "destination_port": int(features["Destination Port"]),
        "packets_sent": int(features["Total Fwd Packets"]),
        "packets_received": int(features["Total Backward Packets"]),
        "bytes_sent": _human_bytes(features["Total Length of Fwd Packets"]),
        "bytes_received": _human_bytes(features["Total Length of Bwd Packets"]),
        "duration_seconds": round(float(features["Flow Duration"]) / 1e6, 2),
    }


def build_prompt(evidence: dict) -> str:
    lines = [f"- {k.replace('_', ' ')}: {v}" for k, v in evidence.items()]
    return (
        "Evidence from the NetPulse detection engine:\n"
        + "\n".join(lines)
        + "\n\nExplain this finding."
    )


def safe_prompt(text: str):
    """Redact anything sensitive. Returns (clean_text, number_redacted)."""
    clean, findings = redact_text(text)
    return clean, len(findings)


def template_explanation(ev: dict) -> str:
    if ev["risk_level"] == "High":
        head = (
            f"This flow closely matches the pattern of a {ev['model_prediction']} attack "
            f"(model confidence {ev['model_confidence']})."
        )
    elif ev["risk_level"] == "Medium":
        head = "This flow is suspicious but not clear-cut: " + ev["detection_reason"].lower() + "."
    else:
        head = "This flow looks like normal traffic to both detection models."
    body = (
        f" It went to port {ev['destination_port']}, sending {ev['packets_sent']} packets "
        f"({ev['bytes_sent']}) and receiving {ev['packets_received']} ({ev['bytes_received']}) "
        f"over {ev['duration_seconds']} seconds."
    )
    tail = (
        " These are machine-learning estimates and can be wrong."
        "\nSuggested check: see which application opened this connection and whether it was expected."
    )
    return head + body + tail



def _call_gemini(prompt: str):
    """Make one time-limited Gemini request; return None on failure."""
    key = os.getenv("GEMINI_API_KEY")

    if not key:
        print("Gemini API key not configured. Using offline explanation.")
        return None

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(timeout=15000)
        )

        response = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL") or "gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.2,
                max_output_tokens=250,
            ),
        )

        if not response.candidates:
            print("Gemini returned no candidates. Using offline explanation.")
            return None

        finish = str(response.candidates[0].finish_reason)

        if "MAX_TOKENS" in finish:
            print("Gemini response was incomplete. Using offline explanation.")
            return None

        answer = response.text

        if answer and answer.strip():
            return answer.strip()

        print("Gemini returned an empty response.")
        return None

    except Exception as exc:
        print(f"Gemini unavailable: {type(exc).__name__}. Using offline explanation.")
        return None


def explain(evidence: dict, use_gemini: bool = True) -> dict:
    if use_gemini:
        prompt, _ = safe_prompt(build_prompt(evidence))
        text = _call_gemini(prompt)
        if text:
            return {"text": text, "source": "gemini"}
    return {"text": template_explanation(evidence), "source": "offline template"}


def explain_privacy(findings) -> dict:
    """Explain log-scan results using only counts and types, never values."""
    kinds = {}
    for f in findings:
        kinds[f.kind] = kinds.get(f.kind, 0) + 1
    ev = {"overall_privacy_risk": privacy_risk(findings), "item_types_found": kinds}
    if findings:
        prompt, _ = safe_prompt(
            "A log scan found these types of sensitive items (counts only): "
            f"{ev}. Explain in 3 short sentences why this matters and what to fix."
        )
        text = _call_gemini(prompt)
        if text:
            return {"text": text, "source": "gemini"}
    text = (
        f"The log scan found {sum(kinds.values())} possible sensitive items "
        f"({', '.join(f'{k}: {v}' for k, v in kinds.items()) or 'none'}). "
        "Sensitive values should not be written to logs; mask or remove them."
    )
    return {"text": text, "source": "offline template"}

def explain_beacon(ev: dict) -> dict:
    prompt, _ = safe_prompt(build_prompt(ev))
    text = _call_gemini(prompt)
    if text:
        return {"text": text, "source": "gemini"}
    fallback = (
        f"A repeating pattern was found: {ev['connections_seen']} connections to the same "
        f"external destination ({ev['application']}, port {ev['destination_port']}), roughly "
        f"every {ev['average_gap_seconds']} seconds. Regular timing like this is common for "
        "update checks and background services, but it can also be how unwanted software "
        "contacts a server. Network metadata cannot show what was sent, and these are "
        "statistical estimates that can be wrong.\n"
        "Suggested check: find out which program on this device makes the connection and "
        "whether it is expected."
    )
    return {"text": fallback, "source": "offline template"}

def demo():
    from risk_engine import assess

    rf = joblib.load("models/rf_nfs.joblib")
    iso = joblib.load("models/isolation_forest_nfs.joblib")
    sample = pd.read_parquet("data/demo/replay_sample.parquet").sample(300, random_state=1)
    res = assess(sample[rf["features"]], rf, iso)

    for level in ("High", "Medium", "Low"):
        idx = res.index[res["risk"] == level]
        if len(idx) == 0:
            continue
        i = idx[0]
        ev = build_evidence(sample.loc[i], res.loc[i])
        out = explain(ev)
        print(f"\n=== {level} risk (replay true label: {sample.loc[i, 'Category']}) ===")
        print("Source:", out["source"])
        print(out["text"])


if __name__ == "__main__":
    demo()