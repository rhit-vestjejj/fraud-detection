import pandas as pd

df = pd.read_csv("./Data/decisions.csv")

print(df.groupby("decision").size())