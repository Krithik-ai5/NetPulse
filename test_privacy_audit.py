from privacy_audit import redact_text, scan_text


def kinds(text):
    return {f.kind for f in scan_text(text)}


assert "PHONE" in kinds("call 9876543210 now")
assert "EMAIL" in kinds("mail a.b@example.com please")
assert "CARD" in kinds("card 4111 1111 1111 1111")
assert "CARD" not in kinds("order 1234 5678 9012 3456")  # fails the Luhn check
assert "PAN" in kinds("pan ABCDE1234F")
assert scan_text("Health check passed in 35 ms") == []

clean, _ = redact_text("password=abc123 and phone 9876543210")
assert "abc123" not in clean and "9876543210" not in clean
assert "[REDACTED:PHONE]" in clean

print("All privacy tests passed")