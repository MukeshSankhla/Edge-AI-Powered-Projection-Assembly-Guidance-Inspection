FROM python:3.11-slim

# Install system dependencies for OpenCV and V4L2
RUN apt-get update && apt-get install -y --no-install-recommends \
    v4l-utils \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 5000

ENV HOST=0.0.0.0
ENV PORT=5000
ENV CAMERA_DEVICE=/dev/video0

CMD ["python", "app.py"]
