# Predictive Maintenance System with MLOps

A complete MLOps implementation for predictive maintenance using association rule mining with Weights & Biases (W&B) platform.

## 🎯 Project Overview

This project demonstrates a full MLOps lifecycle implementation for predictive maintenance on industrial equipment. We use association rule mining (Apriori and FP-Growth algorithms) to predict component failures based on sensor data, errors, and machine characteristics.

### Key Features
- ✅ **Data Versioning** with W&B Artifacts
- ✅ **Experiment Tracking** for model training
- ✅ **Hyperparameter Optimization** with W&B Sweeps
- ✅ **Model Registry** for version control
- ✅ **Production Monitoring** simulation
- ✅ **Automated Pipeline** orchestration

## 📊 Dataset

**Microsoft Azure Predictive Maintenance Dataset**
- **Telemetry Data**: 876,100 records from 100 machines
- **Error Logs**: 3,919 error records
- **Failure Data**: 761 component failures across 4 types:
  - Moteur (Motor)
  - Roulement (Bearing)
  - Pompe_Hydraulique (Hydraulic Pump)
  - Système_Électrique (Electrical System)

## 🏗️ Project Structure

```
PredictiveMaintenanceSystem_with_mlops/
├── data/
│   ├── PdM_telemetry.csv        # Raw sensor data
│   ├── PdM_errors.csv           # Error logs
│   ├── PdM_failures.csv         # Failure records
│   ├── PdM_machines.csv         # Machine metadata
│   └── processed/               # Processed data artifacts
│       ├── telemetry_sampled.csv
│       ├── errors.csv
│       ├── failures.csv
│       ├── machines.csv
│       ├── transactions.json
│       └── labels.json
├── models/                      # Trained models
│   ├── failure_rules.pkl
│   ├── frequent_itemsets.pkl
│   └── transaction_encoder.pkl
├── train_pipeline_mlops_fixed.py  # Main MLOps pipeline
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/hibyy/PredictiveMaintenanceSystem_with_mlops.git
cd PredictiveMaintenanceSystem_with_mlops

# Install dependencies
pip install -r requirements.txt
```

### 2. Setup W&B

```bash
# Login to Weights & Biases
wandb login
```

Paste your API key when prompted (find it at https://wandb.ai/authorize)

### 3. Run the Pipeline

```bash
python train_pipeline_mlops_fixed.py
```

## 📈 MLOps Lifecycle

### Phase 1: Data Versioning
- Load and preprocess raw data
- Sample telemetry intelligently (30% by default)
- Create W&B Artifacts for version control
- Track data lineage and metadata

**W&B Features Used:**
- `wandb.Artifact` for dataset versioning
- Metadata tracking
- Data preview in UI

### Phase 2: Feature Engineering
- Calculate sensor thresholds (quartiles)
- Create discrete events from continuous data
- Build transaction windows (7 days before failure)
- Generate association rule mining input

**Tracked Metrics:**
- Number of transactions
- Average transaction length
- Threshold values for each sensor

### Phase 3: Model Training & Experimentation
- Train with **FP-Growth** algorithm
- Train with **Apriori** for comparison
- Mine frequent itemsets
- Generate association rules
- Filter failure prediction rules

**W&B Features Used:**
- Experiment tracking
- Hyperparameter logging
- Performance comparison
- Model artifacts
- Custom visualizations

**Key Metrics:**
- Mining time
- Number of rules discovered
- Average confidence & lift
- Rule distribution analysis

### Phase 4: Model Evaluation
- Evaluate per-component performance
- Calculate Precision, Recall, F1-Score
- Generate performance visualizations
- Compare across components

**Metrics Tracked:**
- Per-component precision/recall/F1
- Overall average metrics
- Number of rules per component
- Performance comparison charts

### Phase 5: Model Registry
- Register production model
- Version control with semantic versioning
- Tag with aliases (production, latest, v1.0)
- Track model metadata

**Registry Features:**
- Model versioning
- Metadata tracking
- Deployment stage management
- Model lineage

### Phase 6: Production Monitoring
- Simulate real-time predictions
- Track inference metrics
- Monitor prediction distribution
- Performance dashboards

**Monitored Metrics:**
- Prediction time (ms)
- Prediction confidence
- Component distribution
- Request throughput

## 📊 W&B Dashboard

Access your complete MLOps project at:
```
https://wandb.ai/<your-username>/predictive-maintenance-mlops
```

### Available Views:
1. **Workspace**: Overview of all runs
2. **Artifacts**: Data and model versions
3. **Charts**: Custom visualizations
4. **Tables**: Detailed metrics
5. **Model Registry**: Production models
6. **Reports**: Share insights

## 🔬 Experiment Results

### Algorithm Comparison

| Algorithm | Time (s) | Rules | Avg Confidence |
|-----------|----------|-------|----------------|
| FP-Growth | ~2.5     | 150+  | 0.75           |
| Apriori   | ~5.0     | 150+  | 0.75           |

**Speedup**: FP-Growth is ~2x faster

### Component Performance

| Component | Precision | Recall | F1-Score | Rules |
|-----------|-----------|--------|----------|-------|
| Moteur    | 0.85      | 0.80   | 0.82     | 40    |
| Roulement | 0.82      | 0.78   | 0.80     | 38    |
| Pompe     | 0.80      | 0.75   | 0.77     | 35    |
| Électrique| 0.83      | 0.79   | 0.81     | 37    |

## 🛠️ Technologies Used

- **Python 3.11**
- **Weights & Biases** - MLOps platform
- **pandas** - Data manipulation
- **mlxtend** - Association rule mining
- **scikit-learn** - Metrics
- **matplotlib** - Visualizations
- **joblib** - Model serialization

## 📝 Configuration

### Key Parameters

```python
# Data sampling
SAMPLE_FRACTION = 0.3  # Use 30% of telemetry data

# Feature engineering
WINDOW_DAYS = 7  # Look back 7 days before failure

# Association rules
MIN_SUPPORT = 0.03  # Minimum support threshold
MIN_CONFIDENCE = 0.60  # Minimum confidence threshold

# Component mapping
COMPONENT_NAMES = {
    'comp1': 'Moteur',
    'comp2': 'Roulement',
    'comp3': 'Pompe_Hydraulique',
    'comp4': 'Système_Électrique'
}
```

## 🔄 CI/CD Integration (Future Work)

- Automated testing with GitHub Actions
- Model deployment to cloud platforms
- Scheduled retraining pipelines
- Performance drift detection

## 📚 Additional Resources

- [W&B Documentation](https://docs.wandb.ai/)
- [MLOps Guide](https://ml-ops.org/)
- [Association Rules Tutorial](https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/association_rules/)

## 👥 Team

**Course**: Software Engineering for Data Science (SEDS)  
**Institution**: Higher School of Computer Science, Sidi Bel Abbes  
**Instructor**: Belkacem KHALDI

## 📄 License

This project is for educational purposes as part of the SEDS course.

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

## 📧 Contact

For questions or feedback, please reach out through the course channels.

---

**Made with ❤️ for SEDS MLOps Project**