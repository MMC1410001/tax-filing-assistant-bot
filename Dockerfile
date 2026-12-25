# Use the official Python image
FROM python

# Set the working directory
WORKDIR /app
COPY . /app
# Copy the application files to the container
#COPY app/ app/
COPY ./requirements.txt .
#COPY app /app
COPY . .
# Install dependencies
RUN pip install -r requirements.txt
#COPY . .
# Expose the port the app runs on
EXPOSE 8000

# Command to run the application
#CMD ["gunicorn", "-k", "uvicorn.workers.UvicornWorker", "app.main:app", "--bind", "0.0.0.0:8000", "--workers", "4"]
CMD ["uvicorn", "agentmain:app", "--host", "0.0.0.0", "--port", "80"]
