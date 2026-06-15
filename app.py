from fastapi import FastAPI, Query
import pandas as pd
import os
from spellchecker import SpellChecker
from nltk.stem import WordNetLemmatizer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from fuzzywuzzy import fuzz
from datetime import datetime
from func import fetch_and_convert_to_csv

# Import and call load_dotenv to load variables from .env file
from dotenv import load_dotenv
load_dotenv()

# Import the Google Generative AI library
import google.generativeai as genai

# Configure the API key from the environment variable loaded from the .env file
genai.configure(api_key=os.environ["GEMINI_API_KEY"])

spell = SpellChecker()
lemmatizer = WordNetLemmatizer()
app = FastAPI()

script_dir = os.path.dirname(os.path.abspath(__file__))

# Find the most recent product CSV file
latest_file = None
latest_timestamp = 0
for filename in os.listdir(script_dir):
    if filename.startswith('product_') and filename.endswith('.csv'):
        file_path = os.path.join(script_dir, filename)
        file_timestamp = os.path.getmtime(file_path)
        if file_timestamp > latest_timestamp:
            latest_timestamp = file_timestamp
            latest_file = file_path

# Check if the latest file is from today
today = datetime.now().date()
file_is_from_today = False
csv_path = None
if latest_file:
    file_date = datetime.fromtimestamp(latest_timestamp).date()
    if file_date == today:
        file_is_from_today = True
        csv_path = latest_file

# If no file exists or the latest file is not from today, generate a new one
if not file_is_from_today:
    print("No up-to-date file found. Calling func.py to generate it...")
    
    # Generate the new dated filename
    date_str = datetime.now().strftime('%d_%m_%y')
    csv_filename = f"product_{date_str}.csv"
    csv_path = os.path.join(script_dir, csv_filename)

    fetch_and_convert_to_csv()

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Error: The file '{csv_path}' was not created successfully.")
    
print(f"Loading data from {csv_path}...")
df = pd.read_csv(csv_path)
df.columns = df.columns.str.strip().str.lower()
df.rename(columns={
    'id': 'product_id',
    'title': 'product_title'
}, inplace=True)

print("Generating embeddings for all products...")
# Generate embeddings using the Gemini-embedding-001 model
df['combined_text'] = df['product_title'].fillna('').tolist()
try:
    batch_size = 100
    all_embeddings = []
    for i in range(0, len(df['combined_text']), batch_size):
        batch = df['combined_text'][i:i+batch_size]
        result = genai.embed_content(
            model="models/embedding-001",
            content=batch,
            task_type="retrieval_document")
        all_embeddings.extend([e for e in result['embedding']])
    df['embedding'] = all_embeddings
except Exception as e:
    print(f"Error generating embeddings: {e}")
    df['embedding'] = [[]] * len(df) # Fallback to empty list

def excel_like_search(input_str):
    return df[df['product_title'].str.lower().str.contains(input_str, na=False)]

def grammatical_correction(input_str):
    words = input_str.split()
    misspelled = spell.unknown(words)
    corrected_words = [spell.correction(word) if word in misspelled else word for word in words]
    return " ".join(corrected_words)

def lemmatize_input(input_str):
    return lemmatizer.lemmatize(input_str)

def fuzzy_search(input_str, threshold=60):
    """Search product titles using fuzzy matching."""
    results = []
    for idx, title in enumerate(df['product_title']):
        if pd.isna(title):
            continue
        score = fuzz.partial_ratio(input_str.lower(), title.lower()) 
        if score >= threshold:
            results.append((idx, score))

    results = sorted(results, key=lambda x: x[1], reverse=True)
    return df.iloc[[idx for idx, _ in results]]

def semantic_search(query_text):
    try:
        query_embedding_result = genai.embed_content(
            model="models/embedding-001",
            content=query_text,
            task_type="retrieval_query")
        query_embedding = np.array(query_embedding_result['embedding']).reshape(1, -1)
        
        # Check if the dataframe has valid embeddings before computing similarity
        if df['embedding'].empty or not isinstance(df['embedding'].iloc[0], list):
            print("No valid embeddings found for similarity search.")
            return pd.DataFrame()

        # Stack the embeddings from the DataFrame for similarity calculation
        df_embeddings = np.stack(df['embedding'].tolist())
        similarities = cosine_similarity(query_embedding, df_embeddings)
        top_n = 10
        top_indices = similarities.argsort()[0][::-1][:top_n]
        return df.iloc[top_indices]
    except Exception as e:
        print(f"Error during semantic search: {e}")
        return pd.DataFrame()


@app.get("/search")
def search_products(
    query: str = Query(..., description="Search term for products"),
    skip: int = Query(0, ge=0, description="Number of items to skip"),
    limit: int = Query(75, ge=1, le=100, description="Number of items to return")
):
    all_results = pd.DataFrame()

    excel_results = excel_like_search(query.lower())
    if not excel_results.empty:
        all_results = pd.concat([all_results, excel_results])

    corrected_input = grammatical_correction(query)
    if corrected_input != query: 
        corrected_results = excel_like_search(corrected_input.lower())
        if not corrected_results.empty:
            all_results = pd.concat([all_results, corrected_results])

    lemmatized_input = lemmatize_input(query)
    if lemmatized_input != query: 
        lemmatized_results = excel_like_search(lemmatized_input.lower())
        if not lemmatized_results.empty:
            all_results = pd.concat([all_results, lemmatized_results])

    fuzzy_results = fuzzy_search(query)
    if not fuzzy_results.empty:
        all_results = pd.concat([all_results, fuzzy_results])

    semantic_results = semantic_search(query)
    if not semantic_results.empty:
        all_results = pd.concat([all_results, semantic_results])

    if not all_results.empty:
        all_results = all_results.drop_duplicates(subset=['product_id'])

        total_results = len(all_results)
        end_index = min(skip + limit, total_results)
        paginated_results = all_results.iloc[skip:end_index]

        if paginated_results.empty:
            return {"message": "No more matching products found for the given skip and limit."}

        return paginated_results[['product_id', 'product_title']].to_dict(orient="records")

    return {"message": "No matching products found."}