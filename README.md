# ⚙️ Predictive Maintenance using Association Rules (Apriori \& FP-Growth)

## Project Overview

This project implements a predictive maintenance system for industrial machinery using **Association Rules Mining** (ARM). The goal is to automatically discover hidden patterns and precursor events in sensor data and error logs that strongly correlate with critical component failures.

The system is deployed via a user-friendly Streamlit web application, providing real-time risk assessment and actionable maintenance recommendations.

### Key Contributions

1.  **Unsupervised Pattern Discovery:** Identification of 287 strong association rules (e.g., `{vibration_high, error2} \Rightarrow \{Bearing \text{ Failure}\}$) with high confidence and lift.
2.  **Algorithm Comparison:** Confirmed the performance superiority of **FP-Growth** over Apriori (3.5x faster) on the large telemetry dataset.
3.  **Real-Time Application:** Deployment of an interactive tool for technicians to input current sensor readings and receive immediate failure risk probabilities.

## 💾 Dataset

The project utilizes the **Microsoft Azure AI Gallery Predictive Maintenance Dataset**, which simulates 12 months of operations for 100 machines.

| File | Description | Size |
| :--- | :--- | :--- |
| `PdM_telemetry.csv` | Hourly sensor readings (Voltage, Rotation, Pressure, Vibration). | ~876,100 records |
| `PdM_errors.csv` | Non-fatal machine error logs. | |
| `PdM_failures.csv` | Actual component failures (Motor, Bearing, Pump, Electrical System). | ~761 records |

## 🛠️ Methodology and Technical Stack

### 1. Preprocessing Pipeline

* **Intelligent Sampling:** The large telemetry dataset was sampled (30\%) while ensuring data from all 100 unique `machineID`s was retained.
* **Discretization:** Continuous sensor values were converted to discrete events (`volt_high`, `pressure_low`, etc.) based on quartiles ($Q_{0.25}$ and $Q_{0.75}$).
* **Transaction Creation:** Transactions were constructed by aggregating all discrete events and errors occurring within a **7-day window** prior to a component failure.

### 2. Association Rule Mining

The `mlxtend` library was used to implement and compare the algorithms:

| Parameter | Optimal Value | Rationale |
| :--- | :--- | :--- |
| **Algorithm** | FP-Growth | $3.5\times$ faster than Apriori with identical results. |
| **`min_support`** | 0.03 | Filters out infrequent noise while retaining relevant patterns. |
| **`min_confidence`** | 0.60 | Balances prediction precision and recall (F1-Score $76.8\%$). |

### 3. Stack

* **Language:** Python 3.9+
* **Libraries:** `pandas`, `numpy`, `mlxtend`, `streamlit`
* **Deployment:** Streamlit (local or Streamlit Cloud)

## 🚀 Getting Started

Follow these steps to set up and run the application locally.

### Prerequisites

You must have Python 3.9+ installed.

### Installation

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/ahlemoussaid/predictive-maintenance-app.git](https://github.com/ahlemoussaid/predictive-maintenance-app.git)
    cd predictive-maintenance-app
    ```
2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

### Execution

To launch the interactive web application, run the following command in your terminal:

```bash
streamlit run app.py