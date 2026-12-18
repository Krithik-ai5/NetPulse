from explanation import safe_prompt, template_explanation

clean, n = safe_prompt("contact 9876543210 about password=abc12345")
assert "9876543210" not in clean and "abc12345" not in clean and n == 2

ev = {
    "risk_level": "High", "model_prediction": "DoS", "model_confidence": "97%",
    "detection_reason": "x", "destination_port": 80, "packets_sent": 3,
    "packets_received": 0, "bytes_sent": "180 B", "bytes_received": "0 B",
    "duration_seconds": 0.1,
}
assert "DoS" in template_explanation(ev)
print("All explanation tests passed")