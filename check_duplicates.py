
import pandas as pd
from utils.preprocessing import clean_text

df = pd.read_csv('data/WELFake_Dataset.csv')

print("Original records:", len(df))

# Handle missing values
df['title'] = df['title'].fillna('')
df['text'] = df['text'].fillna('')

# Combine original text
df['raw_news'] = df['title'] + ' ' + df['text']

print("Raw duplicate rows:",
      df.duplicated(subset=['raw_news', 'label']).sum())

# Apply our cleaning function
df['news'] = df['raw_news'].apply(clean_text)

# Check empty records
empty = (df['news'].str.strip() == '').sum()
print("Empty records:", empty)

df = df[df['news'].str.strip() != '']

# Check duplicates after cleaning
print("Duplicates after cleaning:",
      df.duplicated(subset=['news', 'label']).sum())

# Check how many records remain
df = df.drop_duplicates(subset=['news', 'label'])

print("Final records:", len(df))

print("\nFinal label distribution:")
print(df['label'].value_counts())
