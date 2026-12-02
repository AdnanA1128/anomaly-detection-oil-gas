# Anomaly Detection in Oil & Gas Sensor Data

This project builds a machine learning system to detect anomalies in industrial sensor data such as pressure, temperature, flow rate, and vibration.

---

## Technologies Used
- Python
- Pandas, NumPy
- Scikit-learn (Isolation Forest)
- Streamlit
- Plotly

---
## Dataset Information

### Synthetic Industrial Sensor Data
- 1,000 timestamped observations
- Four sensor measurements: pressure, temperature, flow rate, and vibration
- 35 artificially injected anomalies
- One-minute sampling intervals

### AI4I 2020 Predictive Maintenance Dataset
- 10,000 observations
- Five numerical input features
- Used for additional anomaly detection analysis

---
## Methodology

1. Generate and load sensor data using NumPy and Pandas.
2. Select relevant numerical features.
3. Normalize sensor measurements using StandardScaler.
4. Apply the Isolation Forest algorithm.
5. Classify observations as normal or anomalous.
6. Visualize results using Streamlit and Plotly.

---
## Features
- Detects abnormal sensor behavior using machine learning  
- Interactive dashboard for visualization  
- Supports multiple sensor types  
- Highlights anomalous observations in interactive time-series charts 

---
## Key Results
- Processed 1,000 synthetic industrial sensor observations.
- Flagged 35 observations as anomalous using Isolation Forest.
- Extended the analysis to a 10,000-record predictive maintenance benchmark.
- Flagged 500 observations in the additional benchmark experiment.
- Developed an interactive dashboard for analyzing four sensor measurements.

The synthetic experiment uses a known anomaly proportion. These results do not establish performance on unseen industrial data.

---
## 📸 Dashboard Preview
 <img width="1440" height="821" alt="dashboard" src="https://github.com/user-attachments/assets/f1daca50-40fe-40d9-9cd9-80f05358828c" />


---

## How to Run

```bash
pip install -r requirements.txt
python generate_data.py
streamlit run app.py
```

To run the predictive maintenance benchmark:

```bash
python real_data_test.py
```


---
## Limitations and Future Improvements

- Incorporate live industrial sensor feeds.
- Evaluate performance on unseen datasets.
- Compare Isolation Forest with alternative detection algorithms.
- Improve anomaly threshold selection.
- Explore deployment for industrial monitoring.
