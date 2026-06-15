# Store Search Service

A hybrid search engine microservice for store products. It combines keyword matching, spelling correction, lemmatization, fuzzy string matching, and AI-powered semantic search to provide robust and intelligent product search results.

---

## 🚀 Key Features

*   **Hybrid Search Pipeline**:
    1.  **Exact Substring Search**: Quick match for exact terms.
    2.  **Spelling Correction**: Automatically detects and corrects typos using `pyspellchecker`.
    3.  **Lemmatization**: Normalizes query terms using NLTK's `WordNetLemmatizer`.
    4.  **Fuzzy Matching**: Matches partial and approximate titles using `FuzzyWuzzy` (Levenshtein distance).
    5.  **Semantic Search**: Extracts deep context using Google's Gemini Embeddings (`models/embedding-001`) with Cosine Similarity comparison.
*   **Daily Catalog Update**: An integrated cron job updates the product catalog daily at midnight by querying the backend API.
*   **Microservice & CLI Modes**: Available as a containerized FastAPI web service or an interactive CLI utility.
*   **Containerized Environment**: Easy to deploy with Docker and Docker Compose, bundling all libraries, cron tasks, and dependencies.

---

## 🛠️ Tech Stack

*   **Core**: Python 3.11, FastAPI, Uvicorn
*   **Data Processing**: Pandas, NumPy
*   **NLP & Search**:
    *   `google-generativeai` (Gemini embeddings)
    *   `sentence-transformers` (Local embeddings for CLI)
    *   `nltk` (Lemmatizer)
    *   `pyspellchecker` (Spelling correction)
    *   `fuzzywuzzy` & `python-Levenshtein` (Fuzzy matching)
    *   `scikit-learn` (Cosine similarity)
*   **Deployment**: Docker, Docker Compose, Linux Crontab

---

## 📂 Project Structure

```
├── .env                  # Environment variables (GEMINI_API_KEY)
├── .gitignore            # Git ignored files
├── Dockerfile            # Container configuration with Cron setup
├── docker-compose.yml    # Docker Compose orchestration
├── requirements.txt      # Python dependencies
├── app.py                # Main FastAPI search microservice
├── func.py               # Data pipeline: Fetches products and saves to CSV
├── main.py               # Interactive command-line search tool
└── crontab.txt           # Cron schedule definition for daily updates
```

---

## ⚙️ Setup & Configuration

### 1. Set up Environment Variables
Create a `.env` file in the root directory and add your Google Gemini API key:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 2. Run with Docker Compose (Recommended)
This starts both the FastAPI search service and the cron daemon for automatic daily catalog updates.
```bash
docker-compose up --build -d
```
*   The API will be available at **`http://localhost:9200`**.
*   The container name is `my_app`.

### 3. Run Locally (Without Docker)

#### Step A: Install Dependencies
```bash
pip install -r requirements.txt
python -m nltk.downloader wordnet punkt averaged_perceptron_tagger stopwords
```

#### Step B: Fetch the Product Data
```bash
python func.py
```
This downloads the product list and saves it as a dated CSV (e.g., `product_15_06_26.csv`).

#### Step C: Start the Search API
```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```
The FastAPI documentation will be available at `http://localhost:8000/docs`.

---

## 🔌 API Documentation

### Search Products
Search the store catalog using the hybrid search pipeline.

*   **Endpoint**: `/search`
*   **Method**: `GET`
*   **Query Parameters**:
    *   `query` (string, required): The search text.
    *   `skip` (integer, optional, default: `0`): Pagination offset.
    *   `limit` (integer, optional, default: `75`, max: `100`): Maximum results to return.

#### Example Request
```http
GET http://localhost:9200/search?query=protein%20powder&limit=5
```

#### Example Response
```json
[
  {
    "product_id": 1234,
    "product_title": "Organic Whey Protein Powder Chocolate"
  },
  {
    "product_id": 5678,
    "product_title": "Plant-Based Protein Powder Vanilla"
  }
]
```

---

## 🖥️ Interactive CLI Utility (`main.py`)

An interactive command-line search tool is available for local testing. It runs a local sentence-transformer model (`all-MiniLM-L6-v2`) for semantic similarity instead of calling the Gemini API.

To run the CLI tool:
```bash
python main.py
```

> [!WARNING]  
> The CLI tool (`main.py`) defaults to reading the product database from a hardcoded absolute file path (`C:\Users\GOQii-Samrudhi\Desktop\navi\population_rds\all_products.csv`). If you run the CLI tool outside that environment, you will need to update the file path on line 43 of `main.py` to point to a valid local CSV.
