import pandas as pd
from fuzzywuzzy import fuzz
from spellchecker import SpellChecker
import inflect
from nltk.stem import WordNetLemmatizer
import os
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

p = inflect.engine()
lemmatizer = WordNetLemmatizer()
spell = SpellChecker()

# --- Step A: Generate Product Embeddings (One-Time Process) ---
def generate_embeddings(df):
    """Generates and stores embeddings for all products."""
    print("Loading Sentence-Transformer model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Combine relevant columns into a single string for better context
    df['combined_text'] = df['product_title'].fillna('')
    
    # Generate embeddings for the combined text
    print("Generating embeddings for all products...")
    embeddings = model.encode(df['combined_text'].tolist())
    
    return embeddings, model

# --- Step B & C: Querying for Similar Products (User Interaction) ---
def semantic_search(query_text, model, product_df):
    """Performs a semantic search and returns similar products."""
    query_embedding = model.encode([query_text])
    similarities = cosine_similarity(query_embedding, np.stack(product_df['embedding']))
    
    top_n = 10
    top_indices = similarities.argsort()[0][::-1][:top_n]
    
    return product_df.iloc[top_indices]

try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, r"C:\Users\GOQii-Samrudhi\Desktop\navi\population_rds\all_products.csv")   # <-- new file name
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip().str.lower()
    df.rename(columns={
        'productid': 'product_id',
        'product_title': 'product_title'
    }, inplace=True)
except FileNotFoundError:
    print("File not found. Please ensure 'all_products.csv' is in the correct directory.")
    exit()

if 'product_title' not in df.columns:
    raise ValueError("Column 'product_title' not found in CSV")

product_embeddings, model = generate_embeddings(df)
df['embedding'] = list(product_embeddings)

def excel_like_search(input_str):
    return df[df['product_title'].str.lower().str.contains(input_str, na=False)]

def grammatical_correction(input_str):
    words = input_str.split()
    misspelled = spell.unknown(words)
    corrected_words = [spell.correction(word) if word in misspelled else word for word in words]
    return " ".join(corrected_words)

def lemmatize_input(input_str):
    return lemmatizer.lemmatize(input_str)

while True:
    search_input = input("Search for a product (or type 'exit' to quit): ").strip().lower()

    if search_input == 'exit':
        break

    results = excel_like_search(search_input)

    if results.empty:
        corrected_input = grammatical_correction(search_input)
        results = excel_like_search(corrected_input)

    if results.empty:
        lemmatized_input = lemmatize_input(search_input)
        results = excel_like_search(lemmatized_input)

    if results.empty:
        print("No exact matches found, trying semantic search...")
        results = semantic_search(search_input, model, df)

    if results.empty:
        print("No matching products found.")
    else:
        # Only display product_id and product_title since that's what CSV has
        display_columns = ['product_id', 'product_title']
        existing_columns = [col for col in display_columns if col in results.columns]
        
        sorted_results = results[existing_columns]
        
        print("\nSearch Results:")
        print(sorted_results.to_string(index=False))
