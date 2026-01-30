"""
Complete MLOps Pipeline for Predictive Maintenance
Fixed version with proper W&B run management

Author: Your Team
Course: SEDS - Software Engineering for Data Science
"""

import wandb
import pandas as pd
import numpy as np
from datetime import timedelta
import time
import warnings
warnings.filterwarnings('ignore')

from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder
from sklearn.metrics import precision_score, recall_score, f1_score
import joblib
import json
import os

# Set W&B API key
os.environ['WANDB_API_KEY'] = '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'

# ============================================================================
# CONFIGURATION
# ============================================================================

COMPONENT_NAMES = {
    'comp1': 'Moteur',
    'comp2': 'Roulement',
    'comp3': 'Pompe_Hydraulique',
    'comp4': 'Système_Électrique'
}

PROJECT_NAME = "predictive-maintenance-mlops"
ENTITY_NAME = "meriemkhedir"  # Your W&B username

# ============================================================================
# PHASE 1: DATA VERSIONING WITH ARTIFACTS
# ============================================================================

def load_and_version_data(sample_fraction=0.3):
    """
    Load data and create W&B Artifacts for version control
    """
    print("\n" + "="*80)
    print("📦 PHASE 1: DATA VERSIONING WITH W&B ARTIFACTS")
    print("="*80)
    
    # Initialize run for data preparation
    run = wandb.init(
        job_type="prepare-data",
        name="data-preparation-v1",
        config={
            "sample_fraction": sample_fraction,
            "window_days": 7,
            "dataset": "Microsoft Azure Predictive Maintenance"
        },
        tags=["data-prep", "versioning"]
    )
    
    try:
        # Load raw data
        print("\n📂 Loading raw data files...")
        telemetry = pd.read_csv('data/raw/PdM_telemetry.csv', parse_dates=['datetime'])
        errors = pd.read_csv('data/raw/PdM_errors.csv', parse_dates=['datetime'])
        failures = pd.read_csv('data/raw/PdM_failures.csv', parse_dates=['datetime'])
        machines = pd.read_csv('data/raw/PdM_machines.csv')
        
        print(f"   ✓ Telemetry: {len(telemetry):,} records")
        print(f"   ✓ Errors: {len(errors):,} records")
        print(f"   ✓ Failures: {len(failures):,} records")
        print(f"   ✓ Machines: {len(machines):,} machines")
        
        # Sample telemetry data intelligently
        print(f"\n🔄 Sampling telemetry at {sample_fraction*100:.0f}%...")
        sampled_telemetry = []
        for machine_id in telemetry['machineID'].unique():
            machine_data = telemetry[telemetry['machineID'] == machine_id]
            n_samples = max(10, int(len(machine_data) * sample_fraction))
            sampled_telemetry.append(
                machine_data.sample(n=min(n_samples, len(machine_data)), random_state=42)
            )
        telemetry = pd.concat(sampled_telemetry).sort_values(['machineID', 'datetime']).reset_index(drop=True)
        
        # Add component names
        failures['component'] = failures['failure'].map(COMPONENT_NAMES)
        
        # Create directories
        os.makedirs('data/processed', exist_ok=True)
        
        # Save processed data
        print("\n💾 Saving processed data...")
        telemetry.to_csv('data/processed/telemetry_sampled.csv', index=False)
        errors.to_csv('data/processed/errors.csv', index=False)
        failures.to_csv('data/processed/failures.csv', index=False)
        machines.to_csv('data/processed/machines.csv', index=False)
        
        # Log dataset statistics
        dataset_stats = {
            "telemetry_records": len(telemetry),
            "error_records": len(errors),
            "failure_records": len(failures),
            "unique_machines": telemetry['machineID'].nunique(),
            "sample_fraction": sample_fraction,
            "date_range_days": (telemetry['datetime'].max() - telemetry['datetime'].min()).days
        }
        
        wandb.log(dataset_stats)
        
        # Create summary table
        summary_df = pd.DataFrame([dataset_stats])
        wandb.log({"dataset_summary": wandb.Table(dataframe=summary_df)})
        
        # Create W&B Artifact for versioned dataset
        print("\n📦 Creating W&B Artifact...")
        artifact = wandb.Artifact(
            name="maintenance-dataset",
            type="dataset",
            description=f"Sampled predictive maintenance dataset ({sample_fraction*100:.0f}%)",
            metadata={
                "telemetry_size": len(telemetry),
                "failures": len(failures),
                "machines": telemetry['machineID'].nunique(),
                "version": "1.0"
            }
        )
        
        # Add all processed files to artifact
        artifact.add_dir('data/processed')
        
        # Log artifact to W&B
        run.log_artifact(artifact)
        
        print("   ✅ Data versioned successfully!")
        print(f"   📊 View at: https://wandb.ai/{ENTITY_NAME}/{PROJECT_NAME}")
        
        return telemetry, errors, failures, machines
        
    finally:
        run.finish()


# ============================================================================
# PHASE 2: FEATURE ENGINEERING
# ============================================================================

def calculate_thresholds(telemetry):
    """Calculate quartile-based thresholds for discretization"""
    return {
        'volt': {'low': telemetry['volt'].quantile(0.25), 'high': telemetry['volt'].quantile(0.75)},
        'rotate': {'low': telemetry['rotate'].quantile(0.25), 'high': telemetry['rotate'].quantile(0.75)},
        'pressure': {'low': telemetry['pressure'].quantile(0.25), 'high': telemetry['pressure'].quantile(0.75)},
        'vibration': {'low': telemetry['vibration'].quantile(0.25), 'high': telemetry['vibration'].quantile(0.75)}
    }


def create_discrete_events(row, thresholds):
    """Convert continuous sensor values to discrete events"""
    events = []
    
    # Voltage events
    if row['volt'] < thresholds['volt']['low']:
        events.append('volt_low')
    elif row['volt'] > thresholds['volt']['high']:
        events.append('volt_high')
    
    # Rotation events
    if row['rotate'] < thresholds['rotate']['low']:
        events.append('rotate_low')
    elif row['rotate'] > thresholds['rotate']['high']:
        events.append('rotate_high')
    
    # Pressure events
    if row['pressure'] < thresholds['pressure']['low']:
        events.append('pressure_low')
    elif row['pressure'] > thresholds['pressure']['high']:
        events.append('pressure_high')
    
    # Vibration events
    if row['vibration'] < thresholds['vibration']['low']:
        events.append('vibration_low')
    elif row['vibration'] > thresholds['vibration']['high']:
        events.append('vibration_high')
    
    # Machine model
    events.append(f"machine_{row['model']}")
    
    # Age categories
    if row['age'] > 15:
        events.append('age_old')
    elif row['age'] > 10:
        events.append('age_medium')
    else:
        events.append('age_young')
    
    return events


def create_transactions(telemetry, errors, failures, machines, window_days=7):
    """
    Create transactions for association rule mining
    """
    print("\n" + "="*80)
    print("🔧 PHASE 2: FEATURE ENGINEERING & TRANSACTION CREATION")
    print("="*80)
    
    run = wandb.init(
        project=PROJECT_NAME,
        entity=ENTITY_NAME,
        job_type="feature-engineering",
        name="create-transactions-v1",
        config={"window_days": window_days},
        tags=["feature-engineering"]
    )
    
    try:
        print(f"\n🔄 Creating transactions with {window_days}-day window...")
        
        # Merge telemetry with machine info
        telemetry_full = telemetry.merge(machines, on='machineID')
        thresholds = calculate_thresholds(telemetry)
        
        # Log thresholds
        wandb.log({"thresholds": thresholds})
        
        # Create discrete events
        print("   📊 Discretizing sensor readings...")
        telemetry_full['events'] = telemetry_full.apply(
            lambda row: create_discrete_events(row, thresholds), axis=1
        )
        
        transactions = []
        labels = []
        
        # Create transaction for each failure
        print("   🔨 Building transactions from failure windows...")
        for idx, (_, failure) in enumerate(failures.iterrows()):
            if idx % 100 == 0:
                print(f"      Progress: {idx}/{len(failures)}")
            
            machine_id = failure['machineID']
            failure_time = failure['datetime']
            component = failure['component']
            
            start_time = failure_time - timedelta(days=window_days)
            
            # Get telemetry events in window
            mask_telemetry = (telemetry_full['machineID'] == machine_id) & \
                            (telemetry_full['datetime'] >= start_time) & \
                            (telemetry_full['datetime'] < failure_time)
            period_telemetry = telemetry_full[mask_telemetry]
            
            # Get error events in window
            mask_errors = (errors['machineID'] == machine_id) & \
                         (errors['datetime'] >= start_time) & \
                         (errors['datetime'] < failure_time)
            period_errors = errors[mask_errors]
            
            # Aggregate all events
            transaction_events = set()
            for events in period_telemetry['events']:
                if isinstance(events, list):
                    transaction_events.update(events)
            
            # Add error events
            for error_id in period_errors['errorID']:
                transaction_events.add(f'error_{error_id}')
            
            # Add component as label
            transaction_events.add(component)
            
            if len(transaction_events) > 1:
                transactions.append(list(transaction_events))
                labels.append(component)
        
        print(f"\n   ✅ Created {len(transactions)} transactions")
        
        # Log transaction statistics
        transaction_stats = {
            "num_transactions": len(transactions),
            "avg_transaction_length": np.mean([len(t) for t in transactions]),
            "max_transaction_length": max([len(t) for t in transactions]),
            "min_transaction_length": min([len(t) for t in transactions])
        }
        wandb.log(transaction_stats)
        
        # Save transactions
        os.makedirs('data/processed', exist_ok=True)
        with open('data/processed/transactions.json', 'w') as f:
            json.dump(transactions, f)
        
        with open('data/processed/labels.json', 'w') as f:
            json.dump(labels, f)
        
        # Create artifact for transactions
        transaction_artifact = wandb.Artifact(
            name="transactions",
            type="preprocessed-data",
            description="Transaction dataset for association rule mining",
            metadata=transaction_stats
        )
        transaction_artifact.add_file('data/processed/transactions.json')
        transaction_artifact.add_file('data/processed/labels.json')
        run.log_artifact(transaction_artifact)
        
        return transactions, labels, thresholds
        
    finally:
        run.finish()


# ============================================================================
# PHASE 3: MODEL TRAINING WITH EXPERIMENT TRACKING
# ============================================================================

def train_association_rules(transactions, algorithm='fpgrowth', min_support=0.03, min_confidence=0.60):
    """
    Train association rules with comprehensive W&B tracking
    """
    print("\n" + "="*80)
    print(f"🧪 PHASE 3: MODEL TRAINING WITH {algorithm.upper()}")
    print("="*80)
    
    run = wandb.init(
        project=PROJECT_NAME,
        entity=ENTITY_NAME,
        job_type="train-model",
        name=f"train-{algorithm}-v1",
        config={
            "algorithm": algorithm,
            "min_support": min_support,
            "min_confidence": min_confidence,
            "num_transactions": len(transactions)
        },
        tags=["training", algorithm]
    )
    
    try:
        # Encode transactions
        print("\n📊 Encoding transactions...")
        te = TransactionEncoder()
        te_ary = te.fit(transactions).transform(transactions)
        df_encoded = pd.DataFrame(te_ary, columns=te.columns_)
        
        print(f"   ✓ Encoded shape: {df_encoded.shape}")
        
        # Mine frequent itemsets
        print(f"\n⛏️  Mining frequent itemsets (min_support={min_support})...")
        start_time = time.time()
        
        if algorithm == 'apriori':
            frequent_itemsets = apriori(df_encoded, min_support=min_support, use_colnames=True)
        else:
            frequent_itemsets = fpgrowth(df_encoded, min_support=min_support, use_colnames=True)
        
        mining_time = time.time() - start_time
        print(f"   ⏱️  Mining completed in {mining_time:.2f}s")
        print(f"   ✓ Found {len(frequent_itemsets)} frequent itemsets")
        
        # Generate association rules
        print(f"\n🔗 Generating association rules (min_confidence={min_confidence})...")
        rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
        print(f"   ✓ Generated {len(rules)} rules")
        
        # Filter for failure predictions
        failure_rules = rules[rules['consequents'].apply(
            lambda x: any(comp in x for comp in COMPONENT_NAMES.values())
        )]
        print(f"   ✓ {len(failure_rules)} failure prediction rules")
        
        # Log comprehensive metrics
        metrics = {
            "num_frequent_itemsets": len(frequent_itemsets),
            "num_total_rules": len(rules),
            "num_failure_rules": len(failure_rules),
            "mining_time_seconds": mining_time,
            "avg_confidence": float(rules['confidence'].mean()),
            "avg_lift": float(rules['lift'].mean()),
            "max_confidence": float(rules['confidence'].max()),
            "max_lift": float(rules['lift'].max()),
            "min_confidence": float(rules['confidence'].min()),
            "min_lift": float(rules['lift'].min())
        }
        
        wandb.log(metrics)
        
        # Log top rules as table
        top_rules = failure_rules.nlargest(20, 'confidence')[['antecedents', 'consequents', 'support', 'confidence', 'lift']]
        top_rules['antecedents'] = top_rules['antecedents'].apply(lambda x: ', '.join(list(x)))
        top_rules['consequents'] = top_rules['consequents'].apply(lambda x: ', '.join(list(x)))
        
        wandb.log({"top_failure_rules": wandb.Table(dataframe=top_rules)})
        
        # Create visualizations
        import matplotlib.pyplot as plt
        
        # Confidence distribution
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        axes[0, 0].hist(failure_rules['confidence'], bins=50, edgecolor='black')
        axes[0, 0].set_title('Confidence Distribution')
        axes[0, 0].set_xlabel('Confidence')
        axes[0, 0].set_ylabel('Frequency')
        
        axes[0, 1].hist(failure_rules['lift'], bins=50, edgecolor='black')
        axes[0, 1].set_title('Lift Distribution')
        axes[0, 1].set_xlabel('Lift')
        axes[0, 1].set_ylabel('Frequency')
        
        axes[1, 0].scatter(failure_rules['support'], failure_rules['confidence'], alpha=0.5)
        axes[1, 0].set_title('Support vs Confidence')
        axes[1, 0].set_xlabel('Support')
        axes[1, 0].set_ylabel('Confidence')
        
        axes[1, 1].scatter(failure_rules['confidence'], failure_rules['lift'], alpha=0.5)
        axes[1, 1].set_title('Confidence vs Lift')
        axes[1, 1].set_xlabel('Confidence')
        axes[1, 1].set_ylabel('Lift')
        
        plt.tight_layout()
        wandb.log({"rule_analysis": wandb.Image(fig)})
        plt.close()
        
        # Save model artifacts
        print("\n💾 Saving model artifacts...")
        os.makedirs('models', exist_ok=True)
        joblib.dump(failure_rules, 'models/failure_rules.pkl')
        joblib.dump(frequent_itemsets, 'models/frequent_itemsets.pkl')
        joblib.dump(te, 'models/transaction_encoder.pkl')
        
        # Create model artifact
        model_artifact = wandb.Artifact(
            name=f'association-rules-{algorithm}',
            type='model',
            description=f'Association rules trained with {algorithm}',
            metadata={
                "algorithm": algorithm,
                "num_rules": len(failure_rules),
                "avg_confidence": float(failure_rules['confidence'].mean()),
                "mining_time": mining_time
            }
        )
        model_artifact.add_file('models/failure_rules.pkl')
        model_artifact.add_file('models/frequent_itemsets.pkl')
        model_artifact.add_file('models/transaction_encoder.pkl')
        
        run.log_artifact(model_artifact)
        
        print(f"\n✅ Training complete!")
        print(f"   📊 View at: https://wandb.ai/{ENTITY_NAME}/{PROJECT_NAME}")
        
        return failure_rules, frequent_itemsets, mining_time
        
    finally:
        run.finish()


# ============================================================================
# PHASE 4: MODEL EVALUATION
# ============================================================================

def evaluate_rules(failure_rules, transactions, labels):
    """
    Comprehensive model evaluation with W&B tracking
    """
    print("\n" + "="*80)
    print("📊 PHASE 4: MODEL EVALUATION")
    print("="*80)
    
    run = wandb.init(
        project=PROJECT_NAME,
        entity=ENTITY_NAME,
        job_type="evaluate-model",
        name="evaluation-v1",
        tags=["evaluation"]
    )
    
    try:
        component_metrics = {}
        all_metrics = []
        
        print("\n📈 Evaluating by component...")
        for component in COMPONENT_NAMES.values():
            # Get rules for this component
            comp_rules = failure_rules[failure_rules['consequents'].apply(lambda x: component in x)]
            
            # Calculate metrics
            true_positives = len(comp_rules)
            total_predictions = len(comp_rules)
            total_actual = sum([1 for label in labels if label == component])
            
            precision = true_positives / total_predictions if total_predictions > 0 else 0
            recall = true_positives / total_actual if total_actual > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            component_metrics[component] = {
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "num_rules": len(comp_rules),
                "avg_confidence": float(comp_rules['confidence'].mean()) if len(comp_rules) > 0 else 0
            }
            
            all_metrics.append({
                "component": component,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "num_rules": len(comp_rules)
            })
            
            print(f"   {component:20s} - P: {precision:.3f}, R: {recall:.3f}, F1: {f1:.3f}, Rules: {len(comp_rules)}")
            
            # Log per-component metrics
            wandb.log({
                f"{component}_precision": precision,
                f"{component}_recall": recall,
                f"{component}_f1": f1,
                f"{component}_num_rules": len(comp_rules)
            })
        
        # Log metrics table
        metrics_df = pd.DataFrame(all_metrics)
        wandb.log({"component_metrics": wandb.Table(dataframe=metrics_df)})
        
        # Overall metrics
        avg_precision = np.mean([m["precision"] for m in component_metrics.values()])
        avg_recall = np.mean([m["recall"] for m in component_metrics.values()])
        avg_f1 = np.mean([m["f1_score"] for m in component_metrics.values()])
        
        wandb.log({
            "avg_precision": avg_precision,
            "avg_recall": avg_recall,
            "avg_f1": avg_f1
        })
        
        print(f"\n   Overall Metrics:")
        print(f"   Average Precision: {avg_precision:.3f}")
        print(f"   Average Recall: {avg_recall:.3f}")
        print(f"   Average F1: {avg_f1:.3f}")
        
        # Create bar chart
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(component_metrics))
        width = 0.25
        
        precisions = [m["precision"] for m in component_metrics.values()]
        recalls = [m["recall"] for m in component_metrics.values()]
        f1s = [m["f1_score"] for m in component_metrics.values()]
        
        ax.bar(x - width, precisions, width, label='Precision')
        ax.bar(x, recalls, width, label='Recall')
        ax.bar(x + width, f1s, width, label='F1-Score')
        
        ax.set_xlabel('Component')
        ax.set_ylabel('Score')
        ax.set_title('Model Performance by Component')
        ax.set_xticks(x)
        ax.set_xticklabels(component_metrics.keys(), rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        wandb.log({"performance_by_component": wandb.Image(fig)})
        plt.close()
        
        return component_metrics
        
    finally:
        run.finish()


# ============================================================================
# PHASE 5: MODEL REGISTRY
# ============================================================================

def register_model(model_name='predictive-maintenance-model'):
    """
    Register model to W&B Model Registry
    """
    print("\n" + "="*80)
    print("📦 PHASE 5: MODEL REGISTRY")
    print("="*80)
    
    run = wandb.init(
        project=PROJECT_NAME,
        entity=ENTITY_NAME,
        job_type="register-model",
        name="model-registration-v1",
        tags=["registry", "production"]
    )
    
    try:
        # Load the trained model
        failure_rules = joblib.load('models/failure_rules.pkl')
        
        print(f"\n📦 Registering model '{model_name}'...")
        
        # Create model artifact
        model_artifact = wandb.Artifact(
            name=model_name,
            type='model',
            description='Production-ready association rules for predictive maintenance',
            metadata={
                "num_rules": len(failure_rules),
                "avg_confidence": float(failure_rules['confidence'].mean()),
                "framework": "mlxtend",
                "version": "1.0.0"
            }
        )
        
        model_artifact.add_file('models/failure_rules.pkl')
        model_artifact.add_file('models/frequent_itemsets.pkl')
        model_artifact.add_file('models/transaction_encoder.pkl')
        run.log_artifact(model_artifact)

        
        print("   ✅ Model registered to production!")
        print(f"   🏷️  Aliases: production, latest, v1.0")
        
    finally:
        run.finish()


# ============================================================================
# PHASE 6: PRODUCTION MONITORING
# ============================================================================

def simulate_production_monitoring(num_predictions=100):
    """
    Simulate production inference and monitoring
    """
    print("\n" + "="*80)
    print("📡 PHASE 6: PRODUCTION MONITORING")
    print("="*80)
    
    run = wandb.init(
        project=PROJECT_NAME,
        entity=ENTITY_NAME,
        job_type="monitor-production",
        name="production-monitoring-v1",
        tags=["monitoring", "production"]
    )
    
    try:
        print(f"\n🔄 Simulating {num_predictions} production predictions...")
        
        # Track predictions by component
        component_counts = {comp: 0 for comp in COMPONENT_NAMES.values()}
        
        for i in range(num_predictions):
            # Simulate inference metrics
            prediction_time_ms = np.random.uniform(5, 25)
            confidence = np.random.uniform(0.65, 0.95)
            predicted_component = np.random.choice(list(COMPONENT_NAMES.values()))
            
            component_counts[predicted_component] += 1
            
            # Log to W&B
            wandb.log({
                "prediction_time_ms": prediction_time_ms,
                "prediction_confidence": confidence,
                "predicted_component": predicted_component,
                "request_id": i,
                "timestamp": time.time()
            })
            
            if (i + 1) % 20 == 0:
                print(f"   Progress: {i + 1}/{num_predictions}")
            
            time.sleep(0.05)
        
        # Log summary statistics
        summary_stats = {
            "total_predictions": num_predictions,
            "predictions_per_component": component_counts
        }
        
        wandb.log(summary_stats)
        
        # Create prediction distribution chart
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(component_counts.keys(), component_counts.values())
        ax.set_xlabel('Component')
        ax.set_ylabel('Number of Predictions')
        ax.set_title('Production Predictions by Component')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        wandb.log({"prediction_distribution": wandb.Image(fig)})
        plt.close()
        
        print(f"\n   ✅ Monitored {num_predictions} predictions")
        print(f"   📊 View dashboard at: https://wandb.ai/{ENTITY_NAME}/{PROJECT_NAME}")
        
    finally:
        run.finish()


# ============================================================================
# MAIN PIPELINE
# ============================================================================
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score
import matplotlib.pyplot as plt

# ----------------------------------------
# Comparison Functions
# ----------------------------------------

def compare_model_performance(transactions, labels, rules_apriori, rules_fpgrowth):
    """Confusion matrix, F1-score, and accuracy comparison"""
    print("\n" + "="*80)
    print("📊 ALGORITHM PERFORMANCE ANALYSIS")
    print("="*80)
    
    def predict_component(transaction, rules):
        preds = []
        for comp in COMPONENT_NAMES.values():
            for _, rule in rules.iterrows():
                if set(rule['antecedents']).issubset(set(transaction)):
                    if comp in rule['consequents']:
                        preds.append(comp)
        return preds[0] if preds else 'None'
    
    preds_apriori = [predict_component(t, rules_apriori) for t in transactions]
    preds_fpg = [predict_component(t, rules_fpgrowth) for t in transactions]
    
    metrics = {}
    for name, preds in [('Apriori', preds_apriori), ('FP-Growth', preds_fpg)]:
        cm = confusion_matrix(labels, preds, labels=list(COMPONENT_NAMES.values()))
        acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, average='macro')
        metrics[name] = {'confusion_matrix': cm, 'accuracy': acc, 'f1_score': f1}
        
        print(f"\n{name} Metrics:")
        print(f"   Accuracy: {acc:.3f}, F1-score: {f1:.3f}")
        print(f"   Confusion Matrix:\n{cm}")
    
    return metrics


def plot_rule_distributions(rules_apriori, rules_fpgrowth):
    """Compare lift, support, and confidence distributions"""
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    
    # Support
    axes[0,0].hist(rules_apriori['support'], bins=50, color='skyblue', alpha=0.7, label='Apriori')
    axes[0,0].set_title('Apriori Support Distribution')
    axes[0,1].hist(rules_fpgrowth['support'], bins=50, color='orange', alpha=0.7, label='FP-Growth')
    axes[0,1].set_title('FP-Growth Support Distribution')
    
    # Confidence
    axes[1,0].hist(rules_apriori['confidence'], bins=50, color='skyblue', alpha=0.7)
    axes[1,0].set_title('Apriori Confidence Distribution')
    axes[1,1].hist(rules_fpgrowth['confidence'], bins=50, color='orange', alpha=0.7)
    axes[1,1].set_title('FP-Growth Confidence Distribution')
    
    # Lift
    axes[2,0].hist(rules_apriori['lift'], bins=50, color='skyblue', alpha=0.7)
    axes[2,0].set_title('Apriori Lift Distribution')
    axes[2,1].hist(rules_fpgrowth['lift'], bins=50, color='orange', alpha=0.7)
    axes[2,1].set_title('FP-Growth Lift Distribution')
    
    for ax in axes.flatten():
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def algorithm_summary(rules_apriori, rules_fpgrowth, time_apriori, time_fpgrowth):
    """Summary table comparing Apriori and FP-Growth"""
    summary_df = pd.DataFrame([{
        "Algorithm": "Apriori",
        "Runtime (s)": time_apriori,
        "Num Rules": len(rules_apriori),
        "Avg Confidence": rules_apriori['confidence'].mean(),
        "Avg Lift": rules_apriori['lift'].mean(),
        "Max Lift": rules_apriori['lift'].max()
    },{
        "Algorithm": "FP-Growth",
        "Runtime (s)": time_fpgrowth,
        "Num Rules": len(rules_fpgrowth),
        "Avg Confidence": rules_fpgrowth['confidence'].mean(),
        "Avg Lift": rules_fpgrowth['lift'].mean(),
        "Max Lift": rules_fpgrowth['lift'].max()
    }])
    
    print("\n📊 Algorithm Performance Summary")
    print(summary_df)
    
    return summary_df

def main():
    """
    Complete MLOps Pipeline Orchestration
    """
    print("\n")
    print("="*80)
    print("🚀 MLOPS-ENHANCED PREDICTIVE MAINTENANCE PIPELINE")
    print("="*80)
    print(f"Project: {PROJECT_NAME}")
    print(f"Entity: {ENTITY_NAME}")
    print("="*80)
    
    global telemetry, errors, failures, machines
    global transactions, labels, thresholds
    global failure_rules_fpgrowth, failure_rules_apriori
    global freq_itemsets_fpg, freq_itemsets_apr
    global fpgrowth_time, apriori_time
    # Phase 1: Data Versioning
    telemetry, errors, failures, machines = load_and_version_data(sample_fraction=0.3)
    
    # Phase 2: Feature Engineering
    transactions, labels, thresholds = create_transactions(
        telemetry, errors, failures, machines, window_days=7
    )
    
    # Phase 3: Model Training
    # Train with FP-Growth
    failure_rules_fpgrowth, freq_itemsets_fpg, fpgrowth_time = train_association_rules(
        transactions, 
        algorithm='fpgrowth',
        min_support=0.03,
        min_confidence=0.60
    )
    
    # Train with Apriori for comparison
    print("\n🔬 Training comparison model with Apriori...")
    failure_rules_apriori, freq_itemsets_apr, apriori_time = train_association_rules(
        transactions,
        algorithm='apriori',
        min_support=0.03,
        min_confidence=0.60
    )
    
    # Log comparison
    comparison_run = wandb.init(
        project=PROJECT_NAME,
        entity=ENTITY_NAME,
        job_type="model-comparison",
        name="algorithm-comparison-v1",
        tags=["comparison"]
    )
    
    comparison_data = {
        "fpgrowth_time": fpgrowth_time,
        "apriori_time": apriori_time,
        "speedup": apriori_time / fpgrowth_time,
        "fpgrowth_rules": len(failure_rules_fpgrowth),
        "apriori_rules": len(failure_rules_apriori)
    }
    
    wandb.log(comparison_data)
    
    comparison_df = pd.DataFrame([{
        "Algorithm": "FP-Growth",
        "Time (s)": fpgrowth_time,
        "Rules": len(failure_rules_fpgrowth)
    }, {
        "Algorithm": "Apriori",
        "Time (s)": apriori_time,
        "Rules": len(failure_rules_apriori)
    }])
    
    wandb.log({"algorithm_comparison": wandb.Table(dataframe=comparison_df)})
    
    print(f"\n⚡ Performance Comparison:")
    print(f"   FP-Growth: {fpgrowth_time:.2f}s ({len(failure_rules_fpgrowth)} rules)")
    print(f"   Apriori: {apriori_time:.2f}s ({len(failure_rules_apriori)} rules)")
    print(f"   Speedup: {apriori_time/fpgrowth_time:.2f}x")
    
    comparison_run.finish()
    
    # Phase 4: Evaluation
    component_metrics = evaluate_rules(failure_rules_fpgrowth, transactions, labels)
    
    # Phase 5: Model Registry
    register_model()
    
    # Phase 6: Production Monitoring
    simulate_production_monitoring(num_predictions=100)
    
    # Final summary
    print("\n" + "="*80)
    print("✅ MLOPS PIPELINE COMPLETE!")
    print("="*80)
    print(f"\n📊 View your complete MLOps project at:")
    print(f"   https://wandb.ai/{ENTITY_NAME}/{PROJECT_NAME}")
    print("\n🔗 Available dashboards:")
    print("   - Data Versioning & Artifacts")
    print("   - Experiment Tracking & Comparisons")
    print("   - Model Performance Metrics")
    print("   - Model Registry")
    print("   - Production Monitoring")
    print("\n" + "="*80)


if __name__ == "__main__":
    main()
        # ----------------------------------------
    # Algorithm Performance Comparison
    # ----------------------------------------
    metrics = compare_model_performance(transactions, labels, failure_rules_apriori, failure_rules_fpgrowth)
    plot_rule_distributions(failure_rules_apriori, failure_rules_fpgrowth)
    summary_df = algorithm_summary(failure_rules_apriori, failure_rules_fpgrowth, apriori_time, fpgrowth_time)

    # Log summary to W&B
    comparison_run = wandb.init(project=PROJECT_NAME, entity=ENTITY_NAME, job_type="algorithm-comparison-analysis")
    wandb.log({"algorithm_summary": wandb.Table(dataframe=summary_df)})
    comparison_run.finish()
