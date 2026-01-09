import pandas as pd

df = pd.read_csv("/home/shreyx/Desktop/projects/landslide_detection/phase_d/final_samples_full.csv")

rows_with_1 = df[df["label"] == 1]

print(rows_with_1)
