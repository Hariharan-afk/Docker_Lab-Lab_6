# Use Python 3.11 slim image as base
FROM python:3.11-slim

# Set working directory in container
WORKDIR /app

# Copy requirements first to leverage Docker cache
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the source code
COPY src/ ./src/

# Expose Flask port
EXPOSE 5000

# Default: Train model first, then start API
# To only train: docker run wine-classifier python src/main.py
# To only run API: docker run -p 5000:5000 wine-classifier python src/api.py
CMD python src/main.py && python src/api.py