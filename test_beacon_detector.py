import numpy as np
import pandas as pd

from beacon_detector import find_beacons


def make(ip, starts_s, port=443):
    return pd.DataFrame(
        {
            "dst_ip": ip, "server_name": "", "application": "TLS",
            "Destination Port": port, "start_ms": np.array(starts_s) * 1000.0,
            "upload_bytes": 2000,
        }
    )


regular = make("8.8.8.8", [i * 30 for i in range(10)])
rng = np.random.default_rng(0)
irregular = make("1.1.1.1", np.cumsum(rng.exponential(30, 10)))
local = make("192.168.1.5", [i * 30 for i in range(10)])
few = make("9.9.9.9", [0, 30, 60])

result = find_beacons(pd.concat([regular, irregular, local, few], ignore_index=True))
assert list(result["target"]) == ["8.8.8.8"], result
print("All beacon tests passed")