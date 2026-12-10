
import re

import pandas as pd


# Compiled once at import. Same patterns, same order as before, so output is unchanged.
_URL_RE = re.compile(r'http\S+|www\S+')
_HTML_TAG_RE = re.compile(r'<.*?>')
_NON_ALPHA_RE = re.compile(r'[^a-z\s]')
_WHITESPACE_RE = re.compile(r'\s+')


def clean_text(text):
    """Normalize news text for TF-IDF feature extraction."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""

    if not isinstance(text, str):
        text = str(text)

    text = text.lower()
    text = _URL_RE.sub('', text)            # remove URLs
    text = _HTML_TAG_RE.sub('', text)       # remove HTML tags
    text = _NON_ALPHA_RE.sub(' ', text)     # remove special characters and numbers
    return _WHITESPACE_RE.sub(' ', text).strip()


def _assign_near_duplicate_groups(titles, bodies, news_texts):
    """Group records that share exact text, non-trivial titles, or non-trivial bodies."""
    n = len(news_texts)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    seen_news = {}
    seen_title = {}
    seen_body = {}

    for idx, (title, body, news) in enumerate(zip(titles, bodies, news_texts)):
        if news in seen_news:
            union(idx, seen_news[news])
        else:
            seen_news[news] = idx

        # Group shared non-trivial titles (>= 4 words) to prevent headline-level leakage
        if len(title.split()) >= 4:
            if title in seen_title:
                union(idx, seen_title[title])
            else:
                seen_title[title] = idx

        # Group shared non-trivial bodies (> 50 chars) to prevent body-level leakage
        if len(body) > 50:
            if body in seen_body:
                union(idx, seen_body[body])
            else:
                seen_body[body] = idx

    return [find(i) for i in range(n)]


# Function to preprocess the entire dataset
def preprocess_data(file_path, include_groups=False):
    """Load and clean the WELFake dataset, removing empty and exact duplicate records."""
    df = pd.read_csv(file_path)

    required_cols = {'title', 'text', 'label'}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_cols)}")

    # Remove unnecessary index column
    df = df.drop(columns=['Unnamed: 0'], errors='ignore')

    # Keep only valid binary labels (0 = Real News, 1 = Fake News in WELFake)
    df = df[df['label'].isin([0, 1])].copy()
    df['label'] = df['label'].astype(int)

    # Handle missing values
    df['title'] = df['title'].fillna('')
    df['text'] = df['text'].fillna('')

    # Clean title and body separately so near-duplicate grouping can inspect both
    df['clean_title'] = df['title'].apply(clean_text)
    df['clean_text_body'] = df['text'].apply(clean_text)

    # Combine title and article text
    df['news'] = (df['clean_title'] + ' ' + df['clean_text_body']).str.strip()

    # Remove empty news records
    df = df[df['news'] != ''].copy()

    # Remove exact duplicate (news, label) records
    df = df.drop_duplicates(subset=['news', 'label']).reset_index(drop=True)

    if include_groups:
        df['group_id'] = _assign_near_duplicate_groups(
            df['clean_title'].tolist(),
            df['clean_text_body'].tolist(),
            df['news'].tolist(),
        )
        return df[['news', 'label', 'group_id']]

    # Keep only required columns
    return df[['news', 'label']]

