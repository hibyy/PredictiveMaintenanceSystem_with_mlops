"""
PROJET : Maintenance Prédictive par Association Rules
Interface Streamlit Interactive
Dataset : Microsoft Azure Predictive Maintenance
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import timedelta
import warnings
import time
warnings.filterwarnings('ignore')

from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder
import plotly.express as px
import plotly.graph_objects as go

# Configuration de la page
st.set_page_config(
    page_title="Maintenance Prédictive - Association Rules",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Styles CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# CONSTANTES
# ============================================================================

COMPONENT_NAMES = {
    'comp1': 'Moteur',
    'comp2': 'Roulement',
    'comp3': 'Pompe_Hydraulique',
    'comp4': 'Système_Électrique'
}

COMPONENT_COLORS = {
    'Moteur': '#d62728',
    'Roulement': '#2ca02c',
    'Pompe_Hydraulique': '#ff7f0e',
    'Système_Électrique': '#9467bd'
}

# ============================================================================
# FONCTIONS
# ============================================================================

@st.cache_data
def load_data(sample_fraction=0.3):
    """Charger les données"""
    try:
        telemetry = pd.read_csv('data/raw/PdM_telemetry.csv', parse_dates=['datetime'])
        errors = pd.read_csv('data/raw/PdM_errors.csv', parse_dates=['datetime'])
        failures = pd.read_csv('data/raw/PdM_failures.csv', parse_dates=['datetime'])
        machines = pd.read_csv('data/raw/PdM_machines.csv')
        
        if len(telemetry) > 100000:
            st.sidebar.info(f"📊 Télémétrie échantillonnée à {sample_fraction*100:.0f}%")
            sampled_telemetry = []
            for machine_id in telemetry['machineID'].unique():
                machine_data = telemetry[telemetry['machineID'] == machine_id]
                n_samples = max(10, int(len(machine_data) * sample_fraction))
                sampled_telemetry.append(machine_data.sample(n=min(n_samples, len(machine_data)), random_state=42))
            telemetry = pd.concat(sampled_telemetry).sort_values(['machineID', 'datetime']).reset_index(drop=True)
        
        failures['component'] = failures['failure'].map(COMPONENT_NAMES)
        
        return telemetry, errors, failures, machines
    except FileNotFoundError as e:
        st.error(f"❌ Fichier manquant : {e.filename}")
        st.stop()

def calculate_thresholds(telemetry):
    """Calculer les seuils"""
    return {
        'volt': {'low': telemetry['volt'].quantile(0.25), 'high': telemetry['volt'].quantile(0.75)},
        'rotate': {'low': telemetry['rotate'].quantile(0.25), 'high': telemetry['rotate'].quantile(0.75)},
        'pressure': {'low': telemetry['pressure'].quantile(0.25), 'high': telemetry['pressure'].quantile(0.75)},
        'vibration': {'low': telemetry['vibration'].quantile(0.25), 'high': telemetry['vibration'].quantile(0.75)}
    }

def create_discrete_events(row, thresholds):
    """Convertir en événements discrets"""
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

@st.cache_data
def create_transactions(_telemetry, _errors, _failures, _machines, window_days=7, max_failures=None):
    """Créer transactions"""
    
    if max_failures and len(_failures) > max_failures:
        st.warning(f"⚠️ Limitation à {max_failures} pannes")
        _failures = _failures.sample(n=max_failures, random_state=42)
    
    telemetry_full = _telemetry.merge(_machines, on='machineID')
    thresholds = calculate_thresholds(_telemetry)
    
    st.info("⏳ Création des événements...")
    
    chunk_size = 50000
    events_list = []
    
    for i in range(0, len(telemetry_full), chunk_size):
        chunk = telemetry_full.iloc[i:i+chunk_size].copy()
        chunk['events'] = chunk.apply(lambda row: create_discrete_events(row, thresholds), axis=1)
        events_list.append(chunk)
    
    telemetry_full = pd.concat(events_list, ignore_index=True)
    
    transactions = []
    labels = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    total_failures = len(_failures)
    
    for idx, (_, failure) in enumerate(_failures.iterrows()):
        machine_id = failure['machineID']
        failure_time = failure['datetime']
        component = failure['component']
        
        start_time = failure_time - timedelta(days=window_days)
        
        mask_telemetry = (telemetry_full['machineID'] == machine_id) & \
                        (telemetry_full['datetime'] >= start_time) & \
                        (telemetry_full['datetime'] < failure_time)
        period_telemetry = telemetry_full[mask_telemetry]
        
        mask_errors = (_errors['machineID'] == machine_id) & \
                     (_errors['datetime'] >= start_time) & \
                     (_errors['datetime'] < failure_time)
        period_errors = _errors[mask_errors]
        
        transaction_events = set()
        for events in period_telemetry['events']:
            if isinstance(events, list):
                transaction_events.update(events)
        
        for error_id in period_errors['errorID'].unique():
            transaction_events.add(f'error_{error_id}')
        
        transaction_events.add(f'PANNE_{component}')
        
        transactions.append(list(transaction_events))
        labels.append(component)
        
        if (idx + 1) % 10 == 0 or (idx + 1) == total_failures:
            progress = min(1.0, (idx + 1) / total_failures)
            progress_bar.progress(progress)
            status_text.text(f"Transactions : {idx+1}/{total_failures}")
    
    progress_bar.empty()
    status_text.empty()
    
    return transactions, labels

@st.cache_data
def run_association_rules(transactions, min_support, algorithm='apriori'):
    """Exécuter association rules"""
    te = TransactionEncoder()
    te_array = te.fit(transactions).transform(transactions)
    df_encoded = pd.DataFrame(te_array, columns=te.columns_)
    
    if algorithm == 'apriori':
        frequent_itemsets = apriori(df_encoded, min_support=min_support, use_colnames=True)
    else:
        frequent_itemsets = fpgrowth(df_encoded, min_support=min_support, use_colnames=True)
    
    if len(frequent_itemsets) == 0:
        return None, None
    
    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.5)
    
    failure_rules = rules[rules['consequents'].apply(lambda x: any('PANNE_' in str(item) for item in x))]
    
    return frequent_itemsets, failure_rules

def extract_component(consequents):
    """Extraire composant"""
    for item in consequents:
        if 'PANNE_' in str(item):
            return str(item).replace('PANNE_', '')
    return 'Autre'

# ============================================================================
# INTERFACE
# ============================================================================

def main():
    st.markdown('<p class="main-header">🔧 Maintenance Prédictive par Association Rules</p>', unsafe_allow_html=True)
    
    st.markdown("Application de découverte de patterns de pannes industrielles")
    
    # Sidebar
    st.sidebar.header("⚙️ Configuration")
    
    st.sidebar.subheader("💾 Mémoire")
    sample_fraction = st.sidebar.slider("% Télémétrie", 10, 100, 30, 10) / 100
    max_failures = st.sidebar.slider("Max pannes", 50, 761, 200, 50)
    
    with st.spinner("📂 Chargement..."):
        telemetry, errors, failures, machines = load_data(sample_fraction)
    
    st.sidebar.success(f"✅ {len(failures)} pannes")
    
    st.sidebar.subheader("Paramètres")
    window_days = st.sidebar.slider("Fenêtre (jours)", 3, 14, 7)
    min_support = st.sidebar.slider("Support", 0.01, 0.10, 0.03, 0.01)
    min_confidence = st.sidebar.slider("Confidence", 0.5, 0.95, 0.6, 0.05)
    algorithm = st.sidebar.selectbox("Algorithme", ['apriori', 'fpgrowth'])
    
    run_analysis = st.sidebar.button("🚀 Lancer", type="primary")
    
    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Vue", "🔍 Explorer", "⚙️ Rules", "📈 Viz", "🎯 Prédire"])
    
    # TAB 1
    with tab1:
        st.header("📊 Vue d'ensemble")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Télémétrie", f"{len(telemetry):,}")
        with col2:
            st.metric("Erreurs", f"{len(errors):,}")
        with col3:
            st.metric("Pannes", f"{len(failures):,}")
        with col4:
            st.metric("Machines", f"{len(machines)}")
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Pannes par composant")
            failure_counts = failures['component'].value_counts()
            fig = px.pie(values=failure_counts.values, names=failure_counts.index,
                        color=failure_counts.index, color_discrete_map=COMPONENT_COLORS, hole=0.4)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Pannes par modèle")
            failures_with_model = failures.merge(machines, on='machineID')
            panne_model = pd.crosstab(failures_with_model['model'], failures_with_model['component'])
            fig = px.bar(panne_model, barmode='group', color_discrete_map=COMPONENT_COLORS)
            st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("📡 Statistiques capteurs")
        st.dataframe(telemetry[['volt', 'rotate', 'pressure', 'vibration']].describe(), use_container_width=True)
    
    # TAB 2
    with tab2:
        st.header("🔍 Exploration")
        
        selected_machine = st.selectbox("Machine", sorted(machines['machineID'].unique()))
        
        machine_info = machines[machines['machineID'] == selected_machine].iloc[0]
        machine_failures = failures[failures['machineID'] == selected_machine]
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Modèle", machine_info['model'])
        with col2:
            st.metric("Âge", f"{machine_info['age']} ans")
        with col3:
            st.metric("Pannes", len(machine_failures))
        
        if len(machine_failures) > 0:
            st.subheader(f"Historique - Machine {selected_machine}")
            st.dataframe(machine_failures[['datetime', 'component']].sort_values('datetime'),
                        use_container_width=True, hide_index=True)
            
            st.subheader("Capteurs")
            machine_telemetry = telemetry[telemetry['machineID'] == selected_machine].sort_values('datetime')
            
            sensor = st.selectbox("Capteur", ['volt', 'rotate', 'pressure', 'vibration'])
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=machine_telemetry['datetime'], y=machine_telemetry[sensor],
                                    mode='lines', name=sensor))
            
            for _, failure in machine_failures.iterrows():
                fig.add_shape(type="line", x0=failure['datetime'], x1=failure['datetime'],
                            y0=0, y1=1, yref="paper", line=dict(color="red", width=2, dash="dash"))
                fig.add_annotation(x=failure['datetime'], y=1, yref="paper",
                                 text=failure['component'], showarrow=True)
            
            st.plotly_chart(fig, use_container_width=True)
    
    # TAB 3
    with tab3:
        st.header("⚙️ Association Rules")
        
        if run_analysis:
            with st.spinner("🔄 Transactions..."):
                transactions, labels = create_transactions(telemetry, errors, failures, machines, window_days, max_failures)
            
            st.success(f"✅ {len(transactions)} transactions")
            
            with st.expander("📋 Exemple"):
                idx = st.slider("Transaction #", 0, len(transactions)-1, 0)
                st.write(f"**Composant** : {labels[idx]}")
                st.code('\n'.join(sorted(transactions[idx])))
            
            with st.spinner(f"🔄 {algorithm.upper()}..."):
                start_time = time.time()
                frequent_itemsets, failure_rules = run_association_rules(transactions, min_support, algorithm)
                exec_time = time.time() - start_time
            
            if failure_rules is None or len(failure_rules) == 0:
                st.error("❌ Aucune règle. Réduire min_support.")
            else:
                failure_rules_filtered = failure_rules[failure_rules['confidence'] >= min_confidence]
                
                st.success(f"✅ {len(failure_rules_filtered)} règles en {exec_time:.2f}s")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Itemsets", len(frequent_itemsets))
                with col2:
                    st.metric("Règles", len(failure_rules))
                with col3:
                    st.metric("Lift moy", f"{failure_rules_filtered['lift'].mean():.2f}")
                with col4:
                    st.metric("Conf moy", f"{failure_rules_filtered['confidence'].mean():.2%}")
                
                st.session_state['failure_rules'] = failure_rules_filtered
                st.session_state['telemetry'] = telemetry
                
                st.subheader("🏆 Top règles")
                
                for component in COMPONENT_NAMES.values():
                    with st.expander(f"📦 {component}"):
                        comp_rules = failure_rules_filtered[
                            failure_rules_filtered['consequents'].apply(lambda x: f'PANNE_{component}' in str(x))
                        ].nlargest(5, 'lift')
                        
                        if len(comp_rules) == 0:
                            st.info("Aucune règle")
                        else:
                            for idx, rule in comp_rules.iterrows():
                                st.markdown(f"""
                                **Règle #{idx}**
                                - **SI** : {', '.join(list(rule['antecedents']))}
                                - **ALORS** : {', '.join(list(rule['consequents']))}
                                - Support: {rule['support']:.3f} | Conf: {rule['confidence']:.1%} | Lift: {rule['lift']:.2f}
                                """)
                                st.markdown("---")
        else:
            st.info("👈 Configurez et lancez")
    
    # TAB 4
    with tab4:
        st.header("📈 Visualisations")
        
        if 'failure_rules' in st.session_state:
            failure_rules = st.session_state['failure_rules']
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig = px.histogram(failure_rules, x='confidence', nbins=30, title="Confidence")
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                fig = px.histogram(failure_rules, x='lift', nbins=30, title="Lift", color_discrete_sequence=['green'])
                st.plotly_chart(fig, use_container_width=True)
            
            failure_rules['component'] = failure_rules['consequents'].apply(extract_component)
            
            fig = px.scatter(failure_rules, x='support', y='confidence', color='component',
                           size='lift', color_discrete_map=COMPONENT_COLORS)
            st.plotly_chart(fig, use_container_width=True)
            
            top20 = failure_rules.nlargest(20, 'lift')
            fig = px.bar(top20, x='lift', y=[f"Règle {i+1}" for i in range(len(top20))],
                        color='component', orientation='h', color_discrete_map=COMPONENT_COLORS)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Lancez l'analyse")
    
    # TAB 5 - PRÉDICTIONS AMÉLIORÉES
    with tab5:
        st.header("🎯 Prédiction Avancée")
        
        if 'failure_rules' in st.session_state and 'telemetry' in st.session_state:
            st.markdown("Entrez les valeurs des capteurs pour détecter les risques")
            
            telemetry_cached = st.session_state['telemetry']
            thresholds = calculate_thresholds(telemetry_cached)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("⚙️ Capteurs")
                
                with st.expander("📊 Plages normales"):
                    ref_df = pd.DataFrame({
                        'Capteur': ['Voltage', 'Rotation', 'Pression', 'Vibration'],
                        'Min': [telemetry_cached['volt'].min(), telemetry_cached['rotate'].min(),
                               telemetry_cached['pressure'].min(), telemetry_cached['vibration'].min()],
                        'Bas': [thresholds['volt']['low'], thresholds['rotate']['low'],
                               thresholds['pressure']['low'], thresholds['vibration']['low']],
                        'Haut': [thresholds['volt']['high'], thresholds['rotate']['high'],
                                thresholds['pressure']['high'], thresholds['vibration']['high']],
                        'Max': [telemetry_cached['volt'].max(), telemetry_cached['rotate'].max(),
                               telemetry_cached['pressure'].max(), telemetry_cached['vibration'].max()]
                    })
                    st.dataframe(ref_df, use_container_width=True, hide_index=True)
                
                volt_value = st.number_input("Voltage (V)", 
                    min_value=float(telemetry_cached['volt'].min()),
                    max_value=float(telemetry_cached['volt'].max()),
                    value=float(telemetry_cached['volt'].mean()), step=1.0)
                
                rotate_value = st.number_input("Rotation (RPM)",
                    min_value=float(telemetry_cached['rotate'].min()),
                    max_value=float(telemetry_cached['rotate'].max()),
                    value=float(telemetry_cached['rotate'].mean()), step=10.0)
                
                pressure_value = st.number_input("Pression (bar)",
                    min_value=float(telemetry_cached['pressure'].min()),
                    max_value=float(telemetry_cached['pressure'].max()),
                    value=float(telemetry_cached['pressure'].mean()), step=1.0)
                
                vibration_value = st.number_input("Vibration (mm/s)",
                    min_value=float(telemetry_cached['vibration'].min()),
                    max_value=float(telemetry_cached['vibration'].max()),
                    value=float(telemetry_cached['vibration'].mean()), step=0.1)
                
                def get_sensor_state(value, sensor_name):
                    if value < thresholds[sensor_name]['low']:
                        return 'low', '🔵'
                    elif value > thresholds[sensor_name]['high']:
                        return 'high', '🔴'
                    else:
                        return 'normal', '🟢'
                
                volt_state, volt_icon = get_sensor_state(volt_value, 'volt')
                rotate_state, rotate_icon = get_sensor_state(rotate_value, 'rotate')
                pressure_state, pressure_icon = get_sensor_state(pressure_value, 'pressure')
                vibration_state, vibration_icon = get_sensor_state(vibration_value, 'vibration')
                
                st.markdown("### 📊 États")
                col_a, col_b = st.columns(2)
                with col_a:
                    st.metric("Voltage", f"{volt_state.upper()} {volt_icon}", f"{volt_value:.1f} V")
                    st.metric("Rotation", f"{rotate_state.upper()} {rotate_icon}", f"{rotate_value:.1f} RPM")
                with col_b:
                    st.metric("Pression", f"{pressure_state.upper()} {pressure_icon}", f"{pressure_value:.1f} bar")
                    st.metric("Vibration", f"{vibration_state.upper()} {vibration_icon}", f"{vibration_value:.1f} mm/s")
            
            with col2:
                st.subheader("🏭 Machine")
                machine_model = st.selectbox("Modèle", ['model1', 'model2', 'model3', 'model4'])
                machine_age = st.slider("Âge (années)", 0, 20, 10)
                
                st.info({'model1': '⚠️ Ancien', 'model2': '⚙️ Intermédiaire',
                        'model3': '💧 Récent', 'model4': '✨ Fiable'}[machine_model])
            
            if st.button("🔮 ANALYSER", type="primary", use_container_width=True):
                st.markdown("---")
                
                current_state = set()
                
                if volt_state == 'low':
                    current_state.add('volt_low')
                elif volt_state == 'high':
                    current_state.add('volt_high')
                
                if rotate_state == 'low':
                    current_state.add('rotate_low')
                elif rotate_state == 'high':
                    current_state.add('rotate_high')
                
                if pressure_state == 'low':
                    current_state.add('pressure_low')
                elif pressure_state == 'high':
                    current_state.add('pressure_high')
                
                if vibration_state == 'low':
                    current_state.add('vibration_low')
                elif vibration_state == 'high':
                    current_state.add('vibration_high')
                
                current_state.add(f'machine_{machine_model}')
                if machine_age > 15:
                    current_state.add('age_old')
                elif machine_age > 10:
                    current_state.add('age_medium')
                else:
                    current_state.add('age_young')
                
                st.markdown("### 🔍 Détection erreurs")
                
                predicted_errors = []
                
                # LOGIQUE AMÉLIORÉE - Détection plus sensible
                if vibration_state == 'high' or vibration_value > thresholds['vibration']['high'] * 1.2:
                    predicted_errors.append('error_error2')
                    st.warning("⚠️ error2 : Vibration élevée → Roulement usé")
                
                if vibration_state == 'low' and vibration_value < thresholds['vibration']['low'] * 0.5:
                    predicted_errors.append('error_error2')
                    st.warning("⚠️ error2 : Vibration très basse → Roulement bloqué/arrêt")
                
                if vibration_value == 0:
                    predicted_errors.append('error_error2')
                    st.error("🚨 error2 : Vibration = 0 → ARRÊT MACHINE / Capteur défaillant")
                
                if vibration_state == 'high' and rotate_state in ['high', 'low']:
                    predicted_errors.append('error_error1')
                    st.warning("⚠️ error1 : Vibration + Rotation anormales → Problème mécanique")
                
                if pressure_state in ['low', 'high']:
                    predicted_errors.append('error_error3')
                    st.warning("⚠️ error3 : Pression anormale → Pompe Hydraulique")
                
                if volt_state in ['low', 'high']:
                    predicted_errors.append('error_error4')
                    st.warning("⚠️ error4 : Voltage anormal →probléme Électrique")
                
                anomaly_count = sum([
                    volt_state != 'normal',
                    rotate_state != 'normal',
                    pressure_state != 'normal',
                    vibration_state != 'normal'
                ])
                if anomaly_count >= 2 and machine_age > 10:
                    predicted_errors.append('error_error5')
                    st.warning("⚠️ error5 : Multiples anomalies + Machine âgée")
                
                if len(predicted_errors) == 0:
                    st.success("✅ Aucune erreur détectée")
                
                current_state.update(predicted_errors)
                
                st.markdown("### 🎯 Prédiction pannes")
                
                with st.expander("🔍 État complet"):
                    st.code(', '.join(sorted(current_state)))
                
                failure_rules = st.session_state['failure_rules']
                
                matched_rules = []
                for idx, rule in failure_rules.iterrows():
                    antecedents = set(rule['antecedents'])
                    if len(antecedents) > 0:
                        match_count = len(antecedents.intersection(current_state))
                        match_percent = match_count / len(antecedents)
                        
                        # Matching flexible : 60% suffit (plus sensible)
                        if match_percent >= 0.6:
                            rule_copy = rule.copy()
                            rule_copy['match_percent'] = match_percent
                            rule_copy['match_count'] = match_count
                            rule_copy['total_conditions'] = len(antecedents)
                            matched_rules.append(rule_copy)
                
                if len(matched_rules) == 0:
                    st.success("✅ **AUCUN RISQUE DÉTECTÉ**")
                else:
                    matched_rules_sorted = sorted(matched_rules, 
                        key=lambda x: (x['match_percent'], x['lift']), reverse=True)
                    
                    st.error(f"🚨 **{len(matched_rules)} RISQUE(S) !**")
                    
                    st.markdown("### 📊 Résumé")
                    
                    risks = {}
                    for rule in matched_rules_sorted:
                        comp = extract_component(rule['consequents'])
                        if comp not in risks:
                            risks[comp] = {'max_conf': rule['confidence'], 'count': 0}
                        risks[comp]['count'] += 1
                        risks[comp]['max_conf'] = max(risks[comp]['max_conf'], rule['confidence'])
                    
                    cols = st.columns(len(risks))
                    for idx, (comp, risk) in enumerate(sorted(risks.items(), 
                        key=lambda x: x[1]['max_conf'], reverse=True)):
                        with cols[idx]:
                            st.metric(comp, f"{risk['max_conf']*100:.0f}%", 
                                    f"{risk['count']} règle(s)", delta_color="inverse")
                    
                    st.markdown("---")
                    st.markdown("### 📝 Détails")
                    
                    for idx, rule in enumerate(matched_rules_sorted[:5]):
                        component = extract_component(rule['consequents'])
                        color = COMPONENT_COLORS.get(component, '#gray')
                        
                        st.markdown(f"""
                        <div style="border-left: 4px solid {color}; padding-left: 1rem; margin-bottom: 1rem;">
                        <h4>🚨 Risque #{idx+1} : {component}</h4>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Probabilité", f"{rule['confidence']*100:.1f}%")
                        with col2:
                            st.metric("Lift", f"{rule['lift']:.2f}")
                        with col3:
                            st.metric("Match", f"{rule['match_count']}/{rule['total_conditions']}")
                        
                        st.markdown(f"""
                        **Conditions :** {', '.join(sorted(rule['antecedents']))}
                        
                        **Recommandation :** 🔧 Inspection **{component}** sous 7 jours
                        """)
                        
                        suggestions = {
                            'Moteur': '🔧 Vérifier lubrification, alignement',
                            'Roulement': '⚙️ Inspecter usure, prévoir remplacement',
                            'Pompe_Hydraulique': '💧 Contrôler fuites, joints',
                            'Système_Électrique': '⚡ Tester connexions, fusibles'
                        }
                        
                        if component in suggestions:
                            st.info(f"💡 {suggestions[component]}")

                        st.markdown("---")
                
                st.markdown("### 🎯 Recommandation")
                
                if len(matched_rules) == 0:
                    st.success("✅ Machine OK - Contrôle dans 30j")
                elif len(matched_rules) <= 2:
                    st.warning("⚠️ Surveillance renforcée - Contrôle 14j")
                else:
                    st.error("🚨 INTERVENTION URGENTE sous 7j")
        else:
            st.info("👈 Lancez l'analyse d'abord")

if __name__ == "__main__":
    main()