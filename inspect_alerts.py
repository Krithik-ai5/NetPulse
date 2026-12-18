import pandas as pd

import store

store.init_db()
con = store.connect()
df = pd.read_sql_query("SELECT * FROM flows", con)
con.close()

print("Total flows:", len(df))
print(df["risk"].value_counts(), "\n")
med = df[df["risk"] == "Medium"]
print("Medium flows by reason:")
print(med["reason"].value_counts(), "\n")
print("Medium flows by application and program (top 12):")
print(med.groupby(["application", "process"]).size().sort_values(ascending=False).head(12), "\n")
print("Medium flows by destination port:")
print(med["dst_port"].value_counts().head(8))