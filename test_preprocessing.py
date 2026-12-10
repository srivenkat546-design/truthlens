from utils.preprocessing import preprocess_data

df = preprocess_data('data/WELFake_Dataset.csv')

print("Dataset shape:", df.shape)
print("\nFirst 5 records:")
print(df.head())

print("\nLabel distribution:")
print(df['label'].value_counts())