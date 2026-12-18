import time
import urllib.request

URL = "https://httpbin.org/post"

for i in range(14):
    try:
        req = urllib.request.Request(URL, data=b"x" * 2000, method="POST")
        urllib.request.urlopen(req, timeout=10).read()
        print(i + 1, "sent")
    except Exception as exc:
        print(i + 1, "failed:", type(exc).__name__)
    time.sleep(10)