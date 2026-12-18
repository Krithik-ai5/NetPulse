import pandas as pd

import store

store.init_db()
con = store.connect()
df = pd.read_sql_query(
    "SELECT ts, application, process, server_name, dst_port, predicted, confidence, risk "
    "FROM flows ORDER BY ts DESC LIMIT 25", con)
print(df.to_string())
print()
print(pd.read_sql_query("SELECT risk, COUNT(*) AS flows FROM flows GROUP BY risk", con))
print("Last heartbeat:", store.get_status("heartbeat"))