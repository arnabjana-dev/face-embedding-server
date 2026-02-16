FROM python:3.11.9-slim

WORKDIR /app

# Prevent Python from buffering stdout/stderr
ENV PYTHONUNBUFFERED=1

# Install system deps if needed (optional)
RUN apt-get update && apt-get install -y build-essential && rm -rf /var/lib/apt/lists/*

# Copy requirements first (better caching)
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the code
COPY ./app ./app
COPY ./models ./models

# Expose internal port
EXPOSE 8000

# Run uvicorn
CMD ["uvicorn", "app.main:app", "--port", "8000"]
