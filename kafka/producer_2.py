from kafka import KafkaProducer
from datetime import datetime, timezone
import pandas as pd
import json
import time
import os


KAFKA_BROKER = '127.0.0.1:29092'
TOPIC = 'transactions'

producer = KafkaProducer(
    bootstrap_servers=[KAFKA_BROKER],
    value_serializer=lambda v: json.dumps(v).encode('utf-8'),
    key_serializer=lambda v: v.encode('utf-8')
)


df = pd.read_csv('~/data/fraudTest_new.csv')


for i, row in df.iterrows():
    msg = {
        "transactionId": str(row['transactionId']),
        "sourceAccountId": str(row['sourseAccountId']),
        "destAccountId": str(row['destAccountId']),
        "amount": float(row['ammount']),
        "timestamp": str(row['timestamp']),
        "fraud": int(row['fraud']),
    }

    producer.send(TOPIC, key=msg["transactionId"], value=msg)

    if i % 100 == 0:
        print(f"Sent {i} messages…")
        time.sleep(0.1)

producer.flush()
print(f"Finished sending {len(df)} transactions.")
