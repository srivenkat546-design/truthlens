
import pandas as pd

df = pd.read_csv('data/WELFake_Dataset.csv')

df['title'] = df['title'].fillna('')
df['text'] = df['text'].fillna('')

df['news'] = df['title'] + ' ' + df['text']

print("Original label distribution:")
print(df['label'].value_counts())

print("\nDuplicate records by label:")
print(df[df.duplicated(
    subset=['news', 'label'], keep='first'
)]['label'].value_counts())

print("\nSame news with conflicting labels:")
print(
    df.groupby('news')['label'].nunique().value_counts()
)
