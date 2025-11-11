import pandas as pd

# Change 'your_file.csv' to your actual file name!
df = pd.read_csv('cleaned_animal_disease_prediction.csv')
print(df.head())
print(df.info())
