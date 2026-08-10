import os
import streamlit as st
import requests
import datetime
import pandas as pd

# API URL (assumes FastAPI is running locally on port 8000)
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Demand Prediction Dashboard",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for Premium Design
st.markdown("""
<style>
    .reportview-container .main .block-container{
        padding-top: 2rem;
    }
    .metric-card {
        background-color: #1E1E2E;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        margin-bottom: 20px;
    }
    .metric-value {
        font-size: 32px;
        font-weight: bold;
        color: #4CAF50;
    }
    .metric-label {
        font-size: 14px;
        color: #B0BEC5;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
        border-radius: 5px;
        padding: 10px 24px;
        border: none;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
</style>
""", unsafe_allow_html=True)


def get_api_health():
    try:
        res = requests.get(f"{API_URL}/health")
        return res.json() if res.status_code == 200 else None
    except:
        return None

def fetch_simulation_metrics(params=None):
    try:
        if params is None:
            params = {
                "marge_perdue_par_unite": 15.0,
                "cout_stockage_par_unite": 2.0,
                "safety_stock_pct": 0.20,
                "lead_time_jours": 3
            }
        res = requests.post(f"{API_URL}/simulate", json=params)
        return res.json() if res.status_code == 200 else None
    except:
        return None

def predict_demand(payload):
    try:
        res = requests.post(f"{API_URL}/predict", json=payload)
        if res.status_code == 200:
            return res.json()
        else:
            st.error(f"Erreur API: {res.text}")
            return None
    except Exception as e:
        st.error(f"Connexion à l'API échouée: {e}")
        return None

# Sidebar Navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Aller à :", [
    "📊 Aperçu Business", 
    "🔮 Prévision de Demande", 
    "📈 Simulateur Financier"
])

# Status check
api_health = get_api_health()
if api_health and api_health.get("status") == "online":
    st.sidebar.success("🟢 API en ligne")
else:
    st.sidebar.error("🔴 API hors ligne (Lancer uvicorn api.main:app)")

# ---------------------------------------------------------
# Page 1 : Aperçu Business
# ---------------------------------------------------------
if page == "📊 Aperçu Business":
    st.title("Impact Business du Modèle ML")
    
    metrics = fetch_simulation_metrics()
    if metrics:
        st.markdown("### 🏆 Synthèse de l'impact financier")
        st.info(metrics['pitch'])
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-label'>Gains Financiers Totaux</div>
                <div class='metric-value'>+ {metrics['impact_total_eur']:,.0f} €</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-label'>Taux de Rupture (Avant -> Après)</div>
                <div class='metric-value' style='color:#FFCA28'>{metrics['taux_rupture_ancien']:.1f}% ➔ {metrics['taux_rupture_nouveau']:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-label'>Taux de Surstock (Avant -> Après)</div>
                <div class='metric-value' style='color:#FFCA28'>{metrics['taux_surstock_ancien']:.1f}% ➔ {metrics['taux_surstock_nouveau']:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("### Détails du Backtesting")
        if metrics.get('fold_results'):
            df_folds = pd.DataFrame(metrics['fold_results'])
            st.dataframe(df_folds.style.highlight_min(subset=['taux_rupture_nouveau', 'taux_surstock_nouveau'], color='lightgreen'))
            
            st.bar_chart(df_folds[['taux_rupture_ancien', 'taux_rupture_nouveau']])

    else:
        st.warning("Impossible de récupérer les métriques depuis l'API.")


# ---------------------------------------------------------
# Page 2 : Prévision de Demande
# ---------------------------------------------------------
elif page == "🔮 Prévision de Demande":
    st.title("Outil de Prévision Opérationnelle")
    
    tab1, tab2 = st.tabs(["Prédiction Unitaire", "Prédiction en Lot (CSV)"])
    
    with tab1:
        st.markdown("Utilisez ce formulaire pour obtenir la demande prévue et la quantité de réapprovisionnement.")
        with st.form("prediction_form"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.subheader("Contexte")
                target_date = st.date_input("Date", datetime.date(2024, 6, 15))
                category = st.selectbox("Catégorie", ["Clothing", "Electronics", "Furniture", "Groceries", "Toys"])
                region = st.selectbox("Région", ["East", "North", "South", "West"])
                
            with col2:
                st.subheader("Variables Externes")
                weather = st.selectbox("Météo", ["Cloudy", "Rainy", "Snowy", "Sunny"])
                seasonality = st.selectbox("Saison", ["Autumn", "Spring", "Summer", "Winter"])
                epidemic = st.selectbox("Épidémie (0=Non, 1=Oui)", [0, 1])
                discount = st.slider("Remise (%)", 0, 100, 5)
                price_gap = st.number_input("Écart de prix", value=-2.5)
                
            with col3:
                st.subheader("Historique (Lags & Rolling)")
                lag1 = st.number_input("Demande J-1", value=120.0)
                lag7 = st.number_input("Demande J-7", value=115.0)
                lag14 = st.number_input("Demande J-14", value=118.0)
                roll7 = st.number_input("Moyenne Mobile 7J", value=117.5)
                roll30 = st.number_input("Moyenne Mobile 30J", value=119.2)
                
            submitted = st.form_submit_button("Lancer la Prédiction")
            
            if submitted:
                payload = {
                    "date": target_date.isoformat(),
                    "category": category,
                    "region": region,
                    "weather": weather,
                    "seasonality": seasonality,
                    "discount": discount,
                    "epidemic": epidemic,
                    "price_gap": price_gap,
                    "demand_lag1": lag1,
                    "demand_lag7": lag7,
                    "demand_lag14": lag14,
                    "demand_roll7_mean": roll7,
                    "demand_roll30_mean": roll30
                }
                
                with st.spinner("Calcul en cours..."):
                    result = predict_demand(payload)
                    
                if result:
                    st.success("Succès !")
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown(f"""
                        <div class='metric-card' style='text-align: center;'>
                            <div class='metric-label'>Demande Prévue</div>
                            <div class='metric-value' style='font-size:48px;'>{result['demand_rounded']} unités</div>
                        </div>
                        """, unsafe_allow_html=True)
                    with c2:
                        st.markdown(f"""
                        <div class='metric-card' style='text-align: center;'>
                            <div class='metric-label'>Stock Recommandé (Safety 20%)</div>
                            <div class='metric-value' style='font-size:48px;color:#2196F3;'>{int(result['stock_recommendation'])} unités</div>
                        </div>
                        """, unsafe_allow_html=True)
                        
    with tab2:
        st.markdown("Uploadez un fichier CSV contenant plusieurs lignes pour une prédiction en lot.")
        st.markdown("Le fichier doit contenir les colonnes : `date, category, region, weather, seasonality, discount, epidemic, price_gap, demand_lag1, demand_lag7, demand_lag14, demand_roll7_mean, demand_roll30_mean`")
        
        uploaded_file = st.file_uploader("Choisir un fichier CSV", type="csv")
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            st.write("Aperçu des données :", df.head())
            
            if st.button("Lancer la prédiction en lot"):
                with st.spinner("Calcul en cours..."):
                    try:
                        records = df.to_dict(orient="records")
                        payload = {"predictions": records}
                        res = requests.post(f"{API_URL}/predict_batch", json=payload)
                        
                        if res.status_code == 200:
                            data = res.json()
                            st.success(f"{data['count']} prédictions effectuées !")
                            
                            results_df = pd.DataFrame(data['predictions'])
                            st.dataframe(results_df[['date', 'category', 'region', 'demand_rounded', 'stock_recommendation']])
                            
                            csv = results_df.to_csv(index=False).encode('utf-8')
                            st.download_button(
                                label="Télécharger les résultats (CSV)",
                                data=csv,
                                file_name='predictions_lot.csv',
                                mime='text/csv',
                            )
                        else:
                            st.error(f"Erreur API: {res.text}")
                    except Exception as e:
                        st.error(f"Erreur lors de la préparation des données : {e}")


# ---------------------------------------------------------
# Page 3 : Simulateur Financier
# ---------------------------------------------------------
elif page == "📈 Simulateur Financier":
    st.title("Simulateur d'Impact Financier")
    st.markdown("Ajustez les paramètres financiers pour évaluer l'impact du modèle ML sur votre rentabilité.")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("### Paramètres Supply Chain")
        marge = st.number_input("Marge perdue / rupture (€)", min_value=1.0, value=15.0)
        cout = st.number_input("Coût stockage excédentaire (€)", min_value=0.1, value=2.0)
        safety = st.slider("Stock de Sécurité (%)", 0.0, 1.0, 0.20, step=0.05)
        lead = st.number_input("Lead Time (Jours)", min_value=1, value=3)
        
        simulate_btn = st.button("Relancer Simulation")
        
    with col2:
        params = {
            "marge_perdue_par_unite": marge,
            "cout_stockage_par_unite": cout,
            "safety_stock_pct": safety,
            "lead_time_jours": lead
        }
        
        # On exécute la simulation si le bouton est cliqué, ou par défaut
        metrics = fetch_simulation_metrics(params)
        
        if metrics:
            st.markdown("### 📊 Résultats de la Simulation")
            st.info(metrics['pitch'])
            
            mc1, mc2 = st.columns(2)
            mc1.metric("Économies sur Surstock", f"{metrics['impact_surstock_eur']:,.0f} €")
            mc2.metric("Ventes Sauvées (Rupture)", f"{metrics['impact_rupture_eur']:,.0f} €")
            
            st.markdown(f"#### 💰 IMPACT TOTAL : **+ {metrics['impact_total_eur']:,.0f} €**")
        else:
            st.error("Simulation impossible (API indisponible)")
