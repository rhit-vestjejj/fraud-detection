# Real-Time Fraud Detection

Two real-time credit card fraud detection systems built on the same problem with different architectures: one models transactions as a **graph**, the other uses **vector similarity** over behavioral features.

| | Graph pipeline | Vector pipeline |
|---|---|---|
| **Idea** | Fraud rings show up as connected patterns between cards, merchants and devices | Fraudulent transactions look like past fraud in behavior space |
| **Model** | Graph neural network (PyTorch Geometric) + XGBoost hybrid | XGBoost with time-based train/test splits |
| **Stack** | Kafka, Neo4j, Cassandra, MongoDB, Docker, React | Redis, PostgreSQL + pgvector, Streamlit |
| **Data** | ~1M streamed transactions | 1.3M+ transactions |
| **Result** | 92% live-inference accuracy | Ranks fraud above legitimate transactions 99% of the time (fraud < 1% of data) |

## Graph pipeline (`graph-pipeline/`)

Transactions stream through Kafka and are stored across Neo4j (relationships), Cassandra (logs) and MongoDB (entities). A dockerized inference service scores each transaction with a GNN + XGBoost hybrid and writes results back to Neo4j within milliseconds for live visualization.

```bash
cd graph-pipeline
docker compose up
```

## Vector pipeline (`vector-pipeline/`)

Keeps each card's recent behavior in Redis and uses pgvector similarity search to compare new transactions against known patterns, then scores them with XGBoost. Results are shown in a Streamlit dashboard.

```bash
cd vector-pipeline
streamlit run dashboard_app.py
```

![Dashboard](vector-pipeline/dashboard.png)

## What I learned

- With fraud under 1% of transactions, accuracy is misleading. Ranking metrics like ROC-AUC say much more about how well the model separates fraud.
- Random train/test splits leak future information. Time-based splits give honest results.
- Graphs catch connected fraud (shared devices, rings). Vector similarity is simpler to run and fast at catching individual behavior that looks off.
