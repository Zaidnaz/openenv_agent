# Use an official lightweight Python image
FROM python:3.10-slim

# Create a non-root user (Hugging Face Spaces requirement)
RUN useradd -m -u 1000 user

# Set the working directory
WORKDIR /app

# Copy requirements first to leverage Docker caching
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of your environment files into the container
COPY . .

# Change ownership of the files to the non-root user
RUN chown -R user:user /app

# Switch to the non-root user
USER user

# Set environment variables required by Hugging Face
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

# Define the default command to run your benchmark
CMD ["python", "baseline.py"]