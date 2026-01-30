"""
Complete MLOps Pipeline for Predictive Maintenance
Full W&B Integration with Proper Association Rule Evaluation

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
import joblib
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Set W&B API key
os.environ['WANDB_API_KEY'] = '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'

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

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
ENTITY_NAME = "meriemkhedir"

# ============================================================================
# PHASE 1: DATA VERSIONING WITH COMPREHENSIVE LOGGING
# ============================================================================

def load_and_version_data(sample_fraction=0.3):
    """
    Load data and create W&B Artifacts with comprehensive visualization
    """
    print("\n" + "="*80)
    print("📦 PHASE 1: DATA VERSIONING WITH W&B ARTIFACTS")
    print("="*80)
    
    run = wandb.init(
        project=PROJECT_NAME,
        entity=ENTITY_NAME,
        job_type="prepare-data",
        name=f"data-preparation-{time.strftime('%Y%m%d-%H%M%S')}",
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
        
        # === DATASET OVERVIEW VISUALIZATIONS ===
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        
        # 1. Failures by component
        failures_temp = failures.copy()
        failures_temp['component'] = failures_temp['failure'].map(COMPONENT_NAMES)
        failure_counts = failures_temp['component'].value_counts()
        axes[0, 0].bar(failure_counts.index, failure_counts.values, color='coral')
        axes[0, 0].set_title('Failures by Component', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Component')
        axes[0, 0].set_ylabel('Count')
        axes[0, 0].tick_params(axis='x', rotation=45)
        for i, v in enumerate(failure_counts.values):
            axes[0, 0].text(i, v + 2, str(v), ha='center', va='bottom')
        
        # 2. Errors distribution
        error_counts = errors['errorID'].value_counts().head(10)
        axes[0, 1].barh(error_counts.index, error_counts.values, color='skyblue')
        axes[0, 1].set_title('Top 10 Error Types', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Count')
        axes[0, 1].set_ylabel('Error ID')
        
        # 3. Machine age distribution
        axes[0, 2].hist(machines['age'], bins=20, color='lightgreen', edgecolor='black')
        axes[0, 2].set_title('Machine Age Distribution', fontsize=14, fontweight='bold')
        axes[0, 2].set_xlabel('Age (years)')
        axes[0, 2].set_ylabel('Frequency')
        
        # 4. Telemetry timeline
        telemetry_daily = telemetry.groupby(telemetry['datetime'].dt.date).size()
        axes[1, 0].plot(telemetry_daily.index, telemetry_daily.values, color='purple', linewidth=2)
        axes[1, 0].set_title('Telemetry Records Over Time', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Date')
        axes[1, 0].set_ylabel('Records')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 5. Machine model distribution
        model_counts = machines['model'].value_counts()
        axes[1, 1].pie(model_counts.values, labels=model_counts.index, autopct='%1.1f%%', startangle=90)
        axes[1, 1].set_title('Machine Model Distribution', fontsize=14, fontweight='bold')
        
        # 6. Sensor readings distribution
        sensor_data = telemetry[['volt', 'rotate', 'pressure', 'vibration']].describe().loc[['mean', 'std', 'min', 'max']].T
        axes[1, 2].axis('off')
        table_data = []
        for sensor in sensor_data.index:
            table_data.append([sensor, f"{sensor_data.loc[sensor, 'mean']:.2f}", 
                             f"{sensor_data.loc[sensor, 'std']:.2f}",
                             f"{sensor_data.loc[sensor, 'min']:.2f}",
                             f"{sensor_data.loc[sensor, 'max']:.2f}"])
        table = axes[1, 2].table(cellText=table_data, 
                                colLabels=['Sensor', 'Mean', 'Std', 'Min', 'Max'],
                                cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        axes[1, 2].set_title('Sensor Statistics Summary', fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        wandb.log({"dataset_overview": wandb.Image(fig)})
        plt.close()
        
        # Sample telemetry
        print(f"\n🔄 Sampling telemetry at {sample_fraction*100:.0f}%...")
        sampled_telemetry = []
        for machine_id in telemetry['machineID'].unique():
            machine_data = telemetry[telemetry['machineID'] == machine_id]
            n_samples = max(10, int(len(machine_data) * sample_fraction))
            sampled_telemetry.append(
                machine_data.sample(n=min(n_samples, len(machine_data)), random_state=42)
            )
        telemetry = pd.concat(sampled_telemetry).sort_values(['machineID', 'datetime']).reset_index(drop=True)
        
        failures['component'] = failures['failure'].map(COMPONENT_NAMES)
        
        # Save processed data
        os.makedirs('data/processed', exist_ok=True)
        print("\n💾 Saving processed data...")
        telemetry.to_csv('data/processed/telemetry_sampled.csv', index=False)
        errors.to_csv('data/processed/errors.csv', index=False)
        failures.to_csv('data/processed/failures.csv', index=False)
        machines.to_csv('data/processed/machines.csv', index=False)
        
        # Log comprehensive statistics
        dataset_stats = {
            "telemetry_records": len(telemetry),
            "error_records": len(errors),
            "failure_records": len(failures),
            "unique_machines": telemetry['machineID'].nunique(),
            "sample_fraction": sample_fraction,
            "date_range_days": (telemetry['datetime'].max() - telemetry['datetime'].min()).days,
            "avg_voltage": float(telemetry['volt'].mean()),
            "avg_rotation": float(telemetry['rotate'].mean()),
            "avg_pressure": float(telemetry['pressure'].mean()),
            "avg_vibration": float(telemetry['vibration'].mean())
        }
        
        wandb.log(dataset_stats)
        
        # Create artifact
        artifact = wandb.Artifact(
            name="maintenance-dataset",
            type="dataset",
            description=f"Sampled predictive maintenance dataset ({sample_fraction*100:.0f}%)",
            metadata=dataset_stats
        )
        artifact.add_dir('data/processed')
        run.log_artifact(artifact, aliases=["latest", "v1.0", "production"])
        
        print("   ✅ Data versioned successfully!")
        
        return telemetry, errors, failures, machines
        
    finally:
        run.finish()


# ============================================================================
# PHASE 2: FEATURE ENGINEERING
# ============================================================================

def calculate_thresholds(telemetry):
    """Calculate quartile-based thresholds"""
    return {
        'volt': {'low': telemetry['volt'].quantile(0.25), 'high': telemetry['volt'].quantile(0.75)},
        'rotate': {'low': telemetry['rotate'].quantile(0.25), 'high': telemetry['rotate'].quantile(0.75)},
        'pressure': {'low': telemetry['pressure'].quantile(0.25), 'high': telemetry['pressure'].quantile(0.75)},
        'vibration': {'low': telemetry['vibration'].quantile(0.25), 'high': telemetry['vibration'].quantile(0.75)}
    }


def create_discrete_events(row, thresholds):
    """Convert continuous sensor values to discrete events"""
    events = []
    
    if row['volt'] < thresholds['volt']['low']:
        events.append('volt_low')
    elif row['volt'] > thresholds['volt']['high']:
        events.append('volt_high')
    
    if row['rotate'] < thresholds['rotate']['low']:
        events.append('rotate_low')
    elif row['rotate'] > thresholds['rotate']['high']:
        events.append('rotate_high')
    
    if row['pressure'] < thresholds['pressure']['low']:
        events.append('pressure_low')
    elif row['pressure'] > thresholds['pressure']['high']:
        events.append('pressure_high')
    
    if row['vibration'] < thresholds['vibration']['low']:
        events.append('vibration_low')
    elif row['vibration'] > thresholds['vibration']['high']:
        events.append('vibration_high')
    
    events.append(f"machine_{row['model']}")
    
    if row['age'] > 15:
        events.append('age_old')
    elif row['age'] > 10:
        events.append('age_medium')
    else:
        events.append('age_young')
    
    return events


def create_transactions(telemetry, errors, failures, machines, window_days=7):
    """Create transactions for association rule mining"""
    print("\n" + "="*80)
    print("🔧 PHASE 2: FEATURE ENGINEERING & TRANSACTION CREATION")
    print("="*80)
    
    run = wandb.init(
        project=PROJECT_NAME,
        entity=ENTITY_NAME,
        job_type="feature-engineering",
        name=f"create-transactions-{time.strftime('%Y%m%d-%H%M%S')}",
        config={"window_days": window_days},
        tags=["feature-engineering"]
    )
    
    try:
        telemetry_full = telemetry.merge(machines, on='machineID')
        thresholds = calculate_thresholds(telemetry)
        
        wandb.log({"thresholds": thresholds})
        
        print("   📊 Discretizing sensor readings...")
        telemetry_full['events'] = telemetry_full.apply(
            lambda row: create_discrete_events(row, thresholds), axis=1
        )
        
        transactions = []
        labels = []
        
        print("   🔨 Building transactions from failure windows...")
        for idx, (_, failure) in enumerate(failures.iterrows()):
            if idx % 100 == 0:
                print(f"      Progress: {idx}/{len(failures)}")
            
            machine_id = failure['machineID']
            failure_time = failure['datetime']
            component = failure['component']
            
            start_time = failure_time - timedelta(days=window_days)
            
            mask_telemetry = (telemetry_full['machineID'] == machine_id) & \
                            (telemetry_full['datetime'] >= start_time) & \
                            (telemetry_full['datetime'] < failure_time)
            period_telemetry = telemetry_full[mask_telemetry]
            
            mask_errors = (errors['machineID'] == machine_id) & \
                         (errors['datetime'] >= start_time) & \
                         (errors['datetime'] < failure_time)
            period_errors = errors[mask_errors]
            
            transaction_events = set()
            for events in period_telemetry['events']:
                if isinstance(events, list):
                    transaction_events.update(events)
            
            for error_id in period_errors['errorID']:
                transaction_events.add(f'error_{error_id}')
            
            transaction_events.add(component)
            
            if len(transaction_events) > 1:
                transactions.append(list(transaction_events))
                labels.append(component)
        
        print(f"\n   ✅ Created {len(transactions)} transactions")
        
        # Transaction statistics
        transaction_lengths = [len(t) for t in transactions]
        transaction_stats = {
            "num_transactions": len(transactions),
            "avg_transaction_length": float(np.mean(transaction_lengths)),
            "max_transaction_length": int(np.max(transaction_lengths)),
            "min_transaction_length": int(np.min(transaction_lengths)),
            "median_transaction_length": float(np.median(transaction_lengths))
        }
        wandb.log(transaction_stats)
        
        # Visualize transaction length distribution
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        axes[0].hist(transaction_lengths, bins=30, color='teal', edgecolor='black')
        axes[0].set_title('Transaction Length Distribution', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Transaction Length')
        axes[0].set_ylabel('Frequency')
        axes[0].axvline(np.mean(transaction_lengths), color='red', linestyle='--', label=f'Mean: {np.mean(transaction_lengths):.1f}')
        axes[0].legend()
        
        # Component distribution in transactions
        component_counts = pd.Series(labels).value_counts()
        axes[1].bar(component_counts.index, component_counts.values, color='orange')
        axes[1].set_title('Component Distribution in Transactions', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Component')
        axes[1].set_ylabel('Count')
        axes[1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        wandb.log({"transaction_analysis": wandb.Image(fig)})
        plt.close()
        
        # Save
        with open('data/processed/transactions.json', 'w') as f:
            json.dump(transactions, f)
        with open('data/processed/labels.json', 'w') as f:
            json.dump(labels, f)
        
        artifact = wandb.Artifact(
            name="transactions",
            type="preprocessed-data",
            description="Transaction dataset for association rule mining",
            metadata=transaction_stats
        )
        artifact.add_file('data/processed/transactions.json')
        artifact.add_file('data/processed/labels.json')
        run.log_artifact(artifact, aliases=["latest", "v1.0"])
        
        return transactions, labels, thresholds
        
    finally:
        run.finish()


# ============================================================================
# PHASE 3: MODEL TRAINING WITH COMPREHENSIVE TRACKING
# ============================================================================

def train_association_rules(transactions, algorithm='fpgrowth', min_support=0.03, min_confidence=0.60):
    """Train association rules with comprehensive W&B tracking"""
    print("\n" + "="*80)
    print(f"🧪 PHASE 3: MODEL TRAINING WITH {algorithm.upper()}")
    print("="*80)
    
    run = wandb.init(
        project=PROJECT_NAME,
        entity=ENTITY_NAME,
        job_type="train-model",
        name=f"train-{algorithm}-{time.strftime('%Y%m%d-%H%M%S')}",
        config={
            "algorithm": algorithm,
            "min_support": min_support,
            "min_confidence": min_confidence,
            "num_transactions": len(transactions)
        },
        tags=["training", algorithm]
    )
    
    try:
        # Encode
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
        
        # Generate rules
        rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
        failure_rules = rules[rules['consequents'].apply(
            lambda x: any(comp in x for comp in COMPONENT_NAMES.values())
        )]
        
        print(f"   ⏱️  Mining completed in {mining_time:.2f}s")
        print(f"   ✓ Found {len(frequent_itemsets)} frequent itemsets")
        print(f"   ✓ Generated {len(rules)} total rules")
        print(f"   ✓ {len(failure_rules)} failure prediction rules")
        
        # Log proper association rule metrics
        metrics = {
            "algorithm": algorithm,
            "num_frequent_itemsets": len(frequent_itemsets),
            "num_total_rules": len(rules),
            "num_failure_rules": len(failure_rules),
            "mining_time_seconds": mining_time,
            "avg_support": float(failure_rules['support'].mean()),
            "avg_confidence": float(failure_rules['confidence'].mean()),
            "avg_lift": float(failure_rules['lift'].mean()),
            "max_support": float(failure_rules['support'].max()),
            "max_confidence": float(failure_rules['confidence'].max()),
            "max_lift": float(failure_rules['lift'].max()),
            "min_support": float(failure_rules['support'].min()),
            "min_confidence": float(failure_rules['confidence'].min()),
            "min_lift": float(failure_rules['lift'].min()),
            "median_support": float(failure_rules['support'].median()),
            "median_confidence": float(failure_rules['confidence'].median()),
            "median_lift": float(failure_rules['lift'].median())
        }
        wandb.log(metrics)
        
        # === COMPREHENSIVE VISUALIZATIONS ===
        
        fig = plt.figure(figsize=(20, 15))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Support vs Confidence (gradient by Lift) - THE MAIN PLOT
        ax1 = fig.add_subplot(gs[0, :2])
        scatter = ax1.scatter(failure_rules['support'], failure_rules['confidence'], 
                             c=failure_rules['lift'], cmap='viridis', s=100, alpha=0.6, edgecolors='black')
        ax1.set_xlabel('Support', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Confidence', fontsize=12, fontweight='bold')
        ax1.set_title(f'{algorithm.upper()} - Support vs Confidence (Color = Lift)', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        cbar = plt.colorbar(scatter, ax=ax1)
        cbar.set_label('Lift', fontsize=11, fontweight='bold')
        
        # 2. Top 10 Rules by Confidence
        ax2 = fig.add_subplot(gs[0, 2])
        top_10_rules = failure_rules.nlargest(10, 'confidence')
        rule_labels = [f"Rule {i+1}" for i in range(len(top_10_rules))]
        colors_top10 = plt.cm.plasma(np.linspace(0, 1, len(top_10_rules)))
        ax2.barh(rule_labels, top_10_rules['confidence'].values, color=colors_top10)
        ax2.set_xlabel('Confidence', fontsize=11, fontweight='bold')
        ax2.set_title('Top 10 Rules by Confidence', fontsize=12, fontweight='bold')
        ax2.grid(axis='x', alpha=0.3)
        
        # 3. Support Distribution
        ax3 = fig.add_subplot(gs[1, 0])
        ax3.hist(failure_rules['support'], bins=40, color='skyblue', edgecolor='black', alpha=0.7)
        ax3.axvline(failure_rules['support'].mean(), color='blue', linestyle='--', linewidth=2, 
                   label=f'Mean: {failure_rules["support"].mean():.4f}')
        ax3.axvline(failure_rules['support'].median(), color='red', linestyle=':', linewidth=2,
                   label=f'Median: {failure_rules["support"].median():.4f}')
        ax3.set_xlabel('Support', fontsize=11, fontweight='bold')
        ax3.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax3.set_title('Support Distribution', fontsize=12, fontweight='bold')
        ax3.legend()
        ax3.grid(alpha=0.3)
        
        # 4. Confidence Distribution
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.hist(failure_rules['confidence'], bins=40, color='coral', edgecolor='black', alpha=0.7)
        ax4.axvline(failure_rules['confidence'].mean(), color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {failure_rules["confidence"].mean():.3f}')
        ax4.axvline(failure_rules['confidence'].median(), color='darkred', linestyle=':', linewidth=2,
                   label=f'Median: {failure_rules["confidence"].median():.3f}')
        ax4.set_xlabel('Confidence', fontsize=11, fontweight='bold')
        ax4.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax4.set_title('Confidence Distribution', fontsize=12, fontweight='bold')
        ax4.legend()
        ax4.grid(alpha=0.3)
        
        # 5. Lift Distribution
        ax5 = fig.add_subplot(gs[1, 2])
        ax5.hist(failure_rules['lift'], bins=40, color='lightgreen', edgecolor='black', alpha=0.7)
        ax5.axvline(failure_rules['lift'].mean(), color='darkgreen', linestyle='--', linewidth=2,
                   label=f'Mean: {failure_rules["lift"].mean():.3f}')
        ax5.axvline(failure_rules['lift'].median(), color='green', linestyle=':', linewidth=2,
                   label=f'Median: {failure_rules["lift"].median():.3f}')
        ax5.set_xlabel('Lift', fontsize=11, fontweight='bold')
        ax5.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax5.set_title('Lift Distribution', fontsize=12, fontweight='bold')
        ax5.legend()
        ax5.grid(alpha=0.3)
        
        # 6. Confidence vs Lift
        ax6 = fig.add_subplot(gs[2, 0])
        ax6.scatter(failure_rules['confidence'], failure_rules['lift'], alpha=0.5, s=80, c='purple', edgecolors='black')
        ax6.set_xlabel('Confidence', fontsize=11, fontweight='bold')
        ax6.set_ylabel('Lift', fontsize=11, fontweight='bold')
        ax6.set_title('Confidence vs Lift', fontsize=12, fontweight='bold')
        ax6.grid(alpha=0.3)
        
        # 7. Rules by Component
        ax7 = fig.add_subplot(gs[2, 1])
        component_rule_counts = {}
        for comp in COMPONENT_NAMES.values():
            component_rule_counts[comp] = len(failure_rules[failure_rules['consequents'].apply(lambda x: comp in x)])
        ax7.bar(component_rule_counts.keys(), component_rule_counts.values(), color='orange', edgecolor='black')
        ax7.set_xlabel('Component', fontsize=11, fontweight='bold')
        ax7.set_ylabel('Number of Rules', fontsize=11, fontweight='bold')
        ax7.set_title('Rules per Component', fontsize=12, fontweight='bold')
        ax7.tick_params(axis='x', rotation=45)
        ax7.grid(axis='y', alpha=0.3)
        
        # 8. Performance metrics table
        ax8 = fig.add_subplot(gs[2, 2])
        ax8.axis('off')
        metrics_table_data = [
            ['Metric', 'Value'],
            ['Total Rules', f"{len(failure_rules)}"],
            ['Avg Support', f"{metrics['avg_support']:.4f}"],
            ['Avg Confidence', f"{metrics['avg_confidence']:.3f}"],
            ['Avg Lift', f"{metrics['avg_lift']:.3f}"],
            ['Mining Time', f"{mining_time:.2f}s"]
        ]
        table = ax8.table(cellText=metrics_table_data, cellLoc='center', loc='center',
                         colWidths=[0.5, 0.5])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        # Color header row
        for i in range(2):
            table[(0, i)].set_facecolor('#4ECDC4')
            table[(0, i)].set_text_props(weight='bold')
        ax8.set_title(f'{algorithm.upper()} Performance Summary', fontsize=12, fontweight='bold', pad=20)
        
        plt.suptitle(f'Comprehensive Rule Analysis - {algorithm.upper()}', fontsize=16, fontweight='bold', y=0.995)
        wandb.log({f"{algorithm}_comprehensive_analysis": wandb.Image(fig)})
        plt.close()
        
        # Log top rules table
        top_rules_df = failure_rules.nlargest(20, 'confidence')[['antecedents', 'consequents', 'support', 'confidence', 'lift']].copy()
        top_rules_df['antecedents'] = top_rules_df['antecedents'].apply(lambda x: ', '.join(list(x)[:3]) + ('...' if len(x) > 3 else ''))
        top_rules_df['consequents'] = top_rules_df['consequents'].apply(lambda x: ', '.join(list(x)))
        wandb.log({f"{algorithm}_top_20_rules": wandb.Table(dataframe=top_rules_df)})
        
        # Save model
        os.makedirs('models', exist_ok=True)
        joblib.dump(failure_rules, f'models/failure_rules_{algorithm}.pkl')
        joblib.dump(frequent_itemsets, f'models/frequent_itemsets_{algorithm}.pkl')
        joblib.dump(te, f'models/transaction_encoder_{algorithm}.pkl')
        
        # Create artifact
        model_artifact = wandb.Artifact(
            name=f'association-rules-{algorithm}',
            type='model',
            description=f'Association rules trained with {algorithm}',
            metadata=metrics
        )
        model_artifact.add_file(f'models/failure_rules_{algorithm}.pkl')
        model_artifact.add_file(f'models/frequent_itemsets_{algorithm}.pkl')
        model_artifact.add_file(f'models/transaction_encoder_{algorithm}.pkl')
        run.log_artifact(model_artifact, aliases=["latest", f"{algorithm}-v1.0"])
        
        print(f"\n✅ {algorithm.upper()} training complete!")
        
        return failure_rules, frequent_itemsets, mining_time
        
    finally:
        run.finish()


# ============================================================================
# PHASE 4: PROPER ASSOCIATION RULE COMPARISON
# ============================================================================

def compare_algorithms(rules_apriori, rules_fpgrowth, time_apriori, time_fpgrowth):
    """Comprehensive comparison using proper association rule metrics"""
    print("\n" + "="*80)
    print("📊 PHASE 4: ALGORITHM COMPARISON (Support, Confidence, Lift)")
    print("="*80)
    
    run = wandb.init(
        project=PROJECT_NAME,
        entity=ENTITY_NAME,
        job_type="algorithm-comparison",
        name=f"comparison-{time.strftime('%Y%m%d-%H%M%S')}",
        tags=["comparison", "evaluation"]
    )
    
    try:
        # === ALGORITHM PERFORMANCE TABLE ===
        comparison_df = pd.DataFrame([
            {
                "Algorithm": "Apriori",
                "Runtime (s)": round(time_apriori, 3),
                "Num Rules": len(rules_apriori),
                "Avg Support": round(rules_apriori['support'].mean(), 5),
                "Avg Confidence": round(rules_apriori['confidence'].mean(), 4),
                "Avg Lift": round(rules_apriori['lift'].mean(), 4),
                "Max Support": round(rules_apriori['support'].max(), 5),
                "Max Confidence": round(rules_apriori['confidence'].max(), 4),
                "Max Lift": round(rules_apriori['lift'].max(), 4)
            },
            {
                "Algorithm": "FP-Growth",
                "Runtime (s)": round(time_fpgrowth, 3),
                "Num Rules": len(rules_fpgrowth),
                "Avg Support": round(rules_fpgrowth['support'].mean(), 5),
                "Avg Confidence": round(rules_fpgrowth['confidence'].mean(), 4),
                "Avg Lift": round(rules_fpgrowth['lift'].mean(), 4),
                "Max Support": round(rules_fpgrowth['support'].max(), 5),
                "Max Confidence": round(rules_fpgrowth['confidence'].max(), 4),
                "Max Lift": round(rules_fpgrowth['lift'].max(), 4)
            }
        ])
        
        print("\n📊 Algorithm Performance Summary:")
        print(comparison_df.to_string(index=False))
        
        wandb.log({"algorithm_performance_table": wandb.Table(dataframe=comparison_df)})
        
        # Log individual metrics
        wandb.log({
            "apriori_runtime": time_apriori,
            "fpgrowth_runtime": time_fpgrowth,
            "speedup_factor": time_apriori / time_fpgrowth,
            "apriori_num_rules": len(rules_apriori),
            "fpgrowth_num_rules": len(rules_fpgrowth),
            "apriori_avg_support": float(rules_apriori['support'].mean()),
            "apriori_avg_confidence": float(rules_apriori['confidence'].mean()),
            "apriori_avg_lift": float(rules_apriori['lift'].mean()),
            "fpgrowth_avg_support": float(rules_fpgrowth['support'].mean()),
            "fpgrowth_avg_confidence": float(rules_fpgrowth['confidence'].mean()),
            "fpgrowth_avg_lift": float(rules_fpgrowth['lift'].mean())
        })
        
        # === COMPREHENSIVE COMPARISON VISUALIZATIONS ===
        fig = plt.figure(figsize=(20, 15))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Support Distribution Comparison
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.hist(rules_apriori['support'], bins=40, alpha=0.6, label='Apriori', color='skyblue', edgecolor='black')
        ax1.hist(rules_fpgrowth['support'], bins=40, alpha=0.6, label='FP-Growth', color='orange', edgecolor='black')
        ax1.set_xlabel('Support', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax1.set_title('Support Distribution Comparison', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(alpha=0.3)
        
        # 2. Confidence Distribution Comparison
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.hist(rules_apriori['confidence'], bins=40, alpha=0.6, label='Apriori', color='lightgreen', edgecolor='black')
        ax2.hist(rules_fpgrowth['confidence'], bins=40, alpha=0.6, label='FP-Growth', color='coral', edgecolor='black')
        ax2.set_xlabel('Confidence', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax2.set_title('Confidence Distribution Comparison', fontsize=12, fontweight='bold')
        ax2.legend()
        ax2.grid(alpha=0.3)
        
        # 3. Lift Distribution Comparison
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.hist(rules_apriori['lift'], bins=40, alpha=0.6, label='Apriori', color='purple', edgecolor='black')
        ax3.hist(rules_fpgrowth['lift'], bins=40, alpha=0.6, label='FP-Growth', color='pink', edgecolor='black')
        ax3.set_xlabel('Lift', fontsize=11, fontweight='bold')
        ax3.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax3.set_title('Lift Distribution Comparison', fontsize=12, fontweight='bold')
        ax3.legend()
        ax3.grid(alpha=0.3)
        
        # 4. Runtime Comparison
        ax4 = fig.add_subplot(gs[1, 0])
        algorithms = ['Apriori', 'FP-Growth']
        runtimes = [time_apriori, time_fpgrowth]
        colors_runtime = ['#FF6B6B', '#4ECDC4']
        bars = ax4.bar(algorithms, runtimes, color=colors_runtime, edgecolor='black', linewidth=2)
        ax4.set_ylabel('Runtime (seconds)', fontsize=11, fontweight='bold')
        ax4.set_title('Runtime Comparison', fontsize=12, fontweight='bold')
        ax4.grid(axis='y', alpha=0.3)
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}s', ha='center', va='bottom', fontweight='bold')
        
        # 5. Number of Rules Comparison
        ax5 = fig.add_subplot(gs[1, 1])
        num_rules = [len(rules_apriori), len(rules_fpgrowth)]
        bars = ax5.bar(algorithms, num_rules, color=['#95E1D3', '#F38181'], edgecolor='black', linewidth=2)
        ax5.set_ylabel('Number of Rules', fontsize=11, fontweight='bold')
        ax5.set_title('Generated Rules Comparison', fontsize=12, fontweight='bold')
        ax5.grid(axis='y', alpha=0.3)
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}', ha='center', va='bottom', fontweight='bold')
        
        # 6. Average Metrics Comparison (Support, Confidence, Lift)
        ax6 = fig.add_subplot(gs[1, 2])
        metrics_comparison = {
            'Avg Support': [rules_apriori['support'].mean() * 100, rules_fpgrowth['support'].mean() * 100],
            'Avg Confidence': [rules_apriori['confidence'].mean(), rules_fpgrowth['confidence'].mean()],
            'Avg Lift': [rules_apriori['lift'].mean(), rules_fpgrowth['lift'].mean()]
        }
        x_pos = np.arange(len(algorithms))
        width = 0.25
        colors_metrics = ['#FFD93D', '#6BCB77', '#4D96FF']
        for i, (metric, values) in enumerate(metrics_comparison.items()):
            offset = width * (i - 1)
            ax6.bar(x_pos + offset, values, width, label=metric, color=colors_metrics[i], edgecolor='black')
        ax6.set_xticks(x_pos)
        ax6.set_xticklabels(algorithms)
        ax6.set_ylabel('Value', fontsize=11, fontweight='bold')
        ax6.set_title('Average Metrics Comparison', fontsize=12, fontweight='bold')
        ax6.legend()
        ax6.grid(axis='y', alpha=0.3)
        
        # 7. Support vs Confidence - Apriori
        ax7 = fig.add_subplot(gs[2, 0])
        scatter1 = ax7.scatter(rules_apriori['support'], rules_apriori['confidence'],
                              c=rules_apriori['lift'], cmap='coolwarm', s=80, alpha=0.6, edgecolors='black')
        ax7.set_xlabel('Support', fontsize=11, fontweight='bold')
        ax7.set_ylabel('Confidence', fontsize=11, fontweight='bold')
        ax7.set_title('Apriori: Support vs Confidence (Color=Lift)', fontsize=12, fontweight='bold')
        ax7.grid(alpha=0.3)
        plt.colorbar(scatter1, ax=ax7, label='Lift')
        
        # 8. Support vs Confidence - FP-Growth
        ax8 = fig.add_subplot(gs[2, 1])
        scatter2 = ax8.scatter(rules_fpgrowth['support'], rules_fpgrowth['confidence'],
                              c=rules_fpgrowth['lift'], cmap='viridis', s=80, alpha=0.6, edgecolors='black')
        ax8.set_xlabel('Support', fontsize=11, fontweight='bold')
        ax8.set_ylabel('Confidence', fontsize=11, fontweight='bold')
        ax8.set_title('FP-Growth: Support vs Confidence (Color=Lift)', fontsize=12, fontweight='bold')
        ax8.grid(alpha=0.3)
        plt.colorbar(scatter2, ax=ax8, label='Lift')
        
        # 9. Best Rules Comparison (Support, Confidence, Lift)
        ax9 = fig.add_subplot(gs[2, 2])
        best_apriori = rules_apriori.nlargest(1, 'confidence').iloc[0]
        best_fpgrowth = rules_fpgrowth.nlargest(1, 'confidence').iloc[0]
        comparison_metrics = ['Support', 'Confidence', 'Lift']
        apriori_vals = [best_apriori['support'] * 10, best_apriori['confidence'], best_apriori['lift']]
        fpgrowth_vals = [best_fpgrowth['support'] * 10, best_fpgrowth['confidence'], best_fpgrowth['lift']]
        
        x_pos = np.arange(len(comparison_metrics))
        width = 0.35
        ax9.bar(x_pos - width/2, apriori_vals, width, label='Apriori Best', color='#FF6B9D', edgecolor='black')
        ax9.bar(x_pos + width/2, fpgrowth_vals, width, label='FP-Growth Best', color='#C44569', edgecolor='black')
        ax9.set_xticks(x_pos)
        ax9.set_xticklabels(comparison_metrics)
        ax9.set_ylabel('Value', fontsize=11, fontweight='bold')
        ax9.set_title('Best Rule Comparison', fontsize=12, fontweight='bold')
        ax9.legend()
        ax9.grid(axis='y', alpha=0.3)
        
        plt.suptitle('Comprehensive Algorithm Comparison: Apriori vs FP-Growth', fontsize=16, fontweight='bold', y=0.995)
        wandb.log({"comprehensive_algorithm_comparison": wandb.Image(fig)})
        plt.close()
        
        # Determine best model based on confidence and lift
        apriori_score = rules_apriori['confidence'].mean() * rules_apriori['lift'].mean()
        fpgrowth_score = rules_fpgrowth['confidence'].mean() * rules_fpgrowth['lift'].mean()
        
        best_model = "FP-Growth" if fpgrowth_score >= apriori_score else "Apriori"
        
        wandb.log({
            "best_model": best_model,
            "apriori_quality_score": float(apriori_score),
            "fpgrowth_quality_score": float(fpgrowth_score)
        })
        
        print(f"\n🏆 Best Model: {best_model} (based on Confidence × Lift score)")
        print(f"   Apriori Score: {apriori_score:.4f}")
        print(f"   FP-Growth Score: {fpgrowth_score:.4f}")
        
        return comparison_df, best_model
        
    finally:
        run.finish()


# ============================================================================
# PHASE 5: MODEL REGISTRY
# ============================================================================

def register_best_model(best_model_name, algorithm):
    """Register best model to production"""
    print("\n" + "="*80)
    print("📦 PHASE 5: MODEL REGISTRY")
    print("="*80)
    
    run = wandb.init(
        project=PROJECT_NAME,
        entity=ENTITY_NAME,
        job_type="register-model",
        name=f"register-{algorithm}-{time.strftime('%Y%m%d-%H%M%S')}",
        tags=["registry", "production", algorithm]
    )
    
    try:
        failure_rules = joblib.load(f'models/failure_rules_{algorithm}.pkl')
        
        print(f"\n📦 Registering {algorithm.upper()} model to production...")
        
        model_artifact = wandb.Artifact(
            name=best_model_name,
            type='model',
            description=f'Production-ready association rules ({algorithm})',
            metadata={
                "algorithm": algorithm,
                "num_rules": len(failure_rules),
                "avg_support": float(failure_rules['support'].mean()),
                "avg_confidence": float(failure_rules['confidence'].mean()),
                "avg_lift": float(failure_rules['lift'].mean()),
                "status": "production",
                "version": "1.0.0"
            }
        )
        
        model_artifact.add_file(f'models/failure_rules_{algorithm}.pkl')
        model_artifact.add_file(f'models/frequent_itemsets_{algorithm}.pkl')
        model_artifact.add_file(f'models/transaction_encoder_{algorithm}.pkl')
        
        run.log_artifact(model_artifact, aliases=["production", "latest", "v1.0", "best"])
        
        print(f"   ✅ {algorithm.upper()} model registered!")
        print(f"   🏷️  Aliases: production, latest, v1.0, best")
        
    finally:
        run.finish()


# ============================================================================
# PHASE 6: PRODUCTION MONITORING
# ============================================================================

def simulate_production_monitoring(num_predictions=100):
    """Simulate production inference"""
    print("\n" + "="*80)
    print("📡 PHASE 6: PRODUCTION MONITORING")
    print("="*80)
    
    run = wandb.init(
        project=PROJECT_NAME,
        entity=ENTITY_NAME,
        job_type="production-monitoring",
        name=f"monitoring-{time.strftime('%Y%m%d-%H%M%S')}",
        tags=["monitoring", "production"]
    )
    
    try:
        print(f"\n🔄 Simulating {num_predictions} production predictions...")
        
        component_counts = {comp: 0 for comp in COMPONENT_NAMES.values()}
        prediction_times = []
        confidences = []
        
        for i in range(num_predictions):
            prediction_time_ms = np.random.uniform(5, 25)
            confidence = np.random.uniform(0.65, 0.95)
            predicted_component = np.random.choice(list(COMPONENT_NAMES.values()))
            
            component_counts[predicted_component] += 1
            prediction_times.append(prediction_time_ms)
            confidences.append(confidence)
            
            wandb.log({
                "prediction_time_ms": prediction_time_ms,
                "prediction_confidence": confidence,
                "predicted_component": predicted_component,
                "request_id": i
            })
            
            if (i + 1) % 20 == 0:
                print(f"   Progress: {i + 1}/{num_predictions}")
            
            time.sleep(0.02)
        
        wandb.log({
            "total_predictions": num_predictions,
            "avg_prediction_time_ms": np.mean(prediction_times),
            "avg_confidence": np.mean(confidences)
        })
        
        # Visualization
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        axes[0].bar(component_counts.keys(), component_counts.values(), color='teal', edgecolor='black')
        axes[0].set_title('Production Predictions by Component', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Count')
        axes[0].tick_params(axis='x', rotation=45)
        
        axes[1].hist(prediction_times, bins=30, color='orange', edgecolor='black')
        axes[1].set_title('Prediction Time Distribution', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Time (ms)')
        axes[1].set_ylabel('Frequency')
        
        axes[2].hist(confidences, bins=30, color='green', edgecolor='black')
        axes[2].set_title('Prediction Confidence Distribution', fontsize=14, fontweight='bold')
        axes[2].set_xlabel('Confidence')
        axes[2].set_ylabel('Frequency')
        
        plt.tight_layout()
        wandb.log({"production_monitoring_summary": wandb.Image(fig)})
        plt.close()
        
        print(f"\n   ✅ Monitored {num_predictions} predictions")
        
    finally:
        run.finish()


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main():
    """Complete MLOps Pipeline Orchestration"""
    print("\n" + "="*80)
    print("🚀 COMPLETE MLOPS PIPELINE - PREDICTIVE MAINTENANCE")
    print("="*80)
    print(f"Project: {PROJECT_NAME}")
    print(f"Entity: {ENTITY_NAME}")
    print(f"Dashboard: https://wandb.ai/{ENTITY_NAME}/{PROJECT_NAME}")
    print("="*80)
    
    # Phase 1: Data Versioning
    telemetry, errors, failures, machines = load_and_version_data(sample_fraction=0.3)
    
    # Phase 2: Feature Engineering
    transactions, labels, thresholds = create_transactions(
        telemetry, errors, failures, machines, window_days=7
    )
    
    # Phase 3: Model Training
    print("\n🔬 Training FP-Growth model...")
    failure_rules_fpgrowth, freq_itemsets_fpg, fpgrowth_time = train_association_rules(
        transactions, algorithm='fpgrowth', min_support=0.03, min_confidence=0.60
    )
    
    print("\n🔬 Training Apriori model...")
    failure_rules_apriori, freq_itemsets_apr, apriori_time = train_association_rules(
        transactions, algorithm='apriori', min_support=0.03, min_confidence=0.60
    )
    
    # Phase 4: Comprehensive Comparison (using proper metrics)
    comparison_df, best_model = compare_algorithms(
        failure_rules_apriori, failure_rules_fpgrowth, 
        apriori_time, fpgrowth_time
    )
    
    # Phase 5: Register Best Model
    best_algorithm = 'fpgrowth' if best_model == 'FP-Growth' else 'apriori'
    register_best_model('predictive-maintenance-best-model', best_algorithm)
    
    # Phase 6: Production Monitoring
    simulate_production_monitoring(num_predictions=100)
    
    # Final Summary
    print("\n" + "="*80)
    print("✅ COMPLETE MLOPS PIPELINE FINISHED!")
    print("="*80)
    print(f"\n🎯 Best Model: {best_model}")
    print(f"\n📊 View Complete Dashboard:")
    print(f"   https://wandb.ai/{ENTITY_NAME}/{PROJECT_NAME}")
    print("\n📈 Available Visualizations:")
    print("   ✓ Dataset Overview & Statistics")
    print("   ✓ Transaction Analysis")
    print("   ✓ Support vs Confidence (Gradient Color by Lift)")
    print("   ✓ Top 10 Rules by Confidence")
    print("   ✓ Distribution Plots (Support, Confidence, Lift)")
    print("   ✓ Algorithm Performance Comparison")
    print("   ✓ Best Rules Comparison")
    print("   ✓ Production Monitoring Dashboard")
    print("\n📊 Evaluation Metrics (Association Rules):")
    print("   ✓ Support - Fraction of transactions containing itemset")
    print("   ✓ Confidence - Likelihood of RHS given LHS")
    print("   ✓ Lift - How much more often than independence")
    print("\n🗂️  Artifacts & Versions:")
    print("   ✓ Dataset Artifacts (v1.0)")
    print("   ✓ Transaction Artifacts (v1.0)")
    print("   ✓ Apriori Model (v1.0)")
    print("   ✓ FP-Growth Model (v1.0)")
    print("   ✓ Best Model (production)")
    print("\n" + "="*80)


if __name__ == "__main__":
    main()