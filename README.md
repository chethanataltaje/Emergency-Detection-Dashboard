# Real-Time Emergency Detection Dashboard

A real-time streaming system that detects and classifies emergency events (Fire, Medical, Traffic, etc.) using Apache Kafka, Apache Spark, and Machine Learning, with a live interactive dashboard built using Streamlit.

---

## Features

- Real-time data streaming using Kafka  
- Stream processing with PySpark  
- ML-based classification (DistilBERT)  
- Interactive dashboard with live updates  
- Categorizes events into:
  - Fire Emergency 🔥  
  - Medical Emergency 🩺  
  - Traffic Accident 🚗  
  - Non-Emergency ✅  

---

## System Architecture

Producer → Kafka → Spark Streaming → ML Model → Output CSV → Streamlit Dashboard

---

## Project Structure

Emergency Detection/
│── app.py                # Streamlit dashboard  
│── producer.py           # Kafka producer  
│── spark_consumer.py     # Spark streaming consumer  
│── model.py              # Prediction logic  
│── train_model.py        # Model training  
│── custom_data.csv       # Custom dataset  
│── requirements.txt      # Dependencies  
│── saved_model/          # Trained model (generated)  
│── output.csv            # Streaming output (generated)  

---

## Setup Instructions

### 1. Clone the repository

git clone https://github.com/chethanataltaje/Emergency-Detection-Dashboard.git  
cd Emergency-Detection-Dashboard  

---

### 2. Create virtual environment

python -m venv venv  
venv\Scripts\activate   (Windows)

---

### 3. Install dependencies

pip install -r requirements.txt  

---

### 4. Train the model

python train_model.py  

---

## Running the Project

### Step 1: Start Kafka (WSL/Linux)

bin/kafka-server-start.sh config/server.properties  

---

### Step 2: Run Producer

python producer.py  

---

### Step 3: Run Spark Consumer

spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1 spark_consumer.py  

---

### Step 4: Run Dashboard (Windows)

streamlit run app.py  

Open in browser:  
http://localhost:8501  

---

## Dashboard Features

- Live incident feed  
- Incident distribution (by category)  
- Confidence trend visualization  
- Filtering by event type  
- Real-time data table  

---

## Notes

- The dataset (911.csv) is NOT included due to GitHub file size limits  
- You can use your own dataset or download similar emergency datasets  
- Ensure Kafka and Spark are running before starting the dashboard  

---

## Technologies Used

- Python  
- Apache Kafka  
- Apache Spark (PySpark)  
- HuggingFace Transformers (DistilBERT)  
- Streamlit  
- Pandas  

---

## Use Cases

- Smart city monitoring  
- Emergency response systems  
- Real-time alert systems  
- Public safety analytics  

---

## Author

Chethana Taltaje  

---

## Acknowledgement

This project demonstrates an end-to-end real-time data pipeline integrating streaming, machine learning, and visualization.
