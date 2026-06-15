FROM python:3.11-slim

# Install cron
RUN apt-get update && apt-get install -y cron && rm -rf /var/lib/apt/lists/*

# Set work directory
WORKDIR /app

COPY requirements.txt ./

RUN pip install --no-cache-dir -r requirements.txt

# Copy your files
COPY * ./

# Install dependencies

# Add crontab file
COPY crontab.txt /etc/cron.d/my-cron

# Give execution rights
RUN chmod 0644 /etc/cron.d/my-cron && \
    crontab /etc/cron.d/my-cron

RUN python -m nltk.downloader -d /usr/local/share/nltk_data \
    wordnet punkt averaged_perceptron_tagger stopwords    

# Start both app.py and cron
CMD ["sh", "-c", "cron && uvicorn app:app"]
