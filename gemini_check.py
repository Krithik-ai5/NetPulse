import os

from dotenv import load_dotenv
from google import genai

load_dotenv()
key = os.getenv("GEMINI_API_KEY")
if not key:
    raise SystemExit("GEMINI_API_KEY not found. Check your .env file.")

client = genai.Client(api_key=key)
names = sorted(m.name for m in client.models.list() if "flash" in m.name.lower())
print("Models with 'flash' in the name:")
for n in names:
    print(" ", n)

model = os.getenv("GEMINI_MODEL")
if model:
    r = client.models.generate_content(
        model=model, contents="Reply with the single word: ready"
    )
    print("\nTest call with", model, "->", r.text)
else:
    print("\nSet GEMINI_MODEL in .env to one of the names above, without the 'models/' prefix.")