from kafka import KafkaProducer
import json, time, random
import pandas as pd

producer = KafkaProducer(
    bootstrap_servers='localhost:9092',
    value_serializer=lambda v: json.dumps(v).encode('utf-8')
)

custom_df = pd.read_csv("data/custom_data.csv")
df_911 = pd.read_csv("data/911.csv")[['title']].dropna()
df_911.rename(columns={'title': 'text'}, inplace=True)

while True:
    msg = random.choice(df_911['text'].tolist() + custom_df['text'].tolist())
    producer.send('emergency_topic', {"text": msg})
    print("Sent:", msg)
    time.sleep(2)