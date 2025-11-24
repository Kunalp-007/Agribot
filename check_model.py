import pandas as pd

df = pd.read_csv("Crop_recommendation.csv")
print(sorted(df['label'].unique()))
