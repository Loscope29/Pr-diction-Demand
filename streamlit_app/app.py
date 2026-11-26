import os
import streamlit as st
import requests
import datetime
import pandas as pd


def _resolve_api_url() -> str:
    """URL de l'API : variable d'environnement, puis secrets Streamlit, puis local."""
    url = os.getenv("API_URL")
    if not url:
        try:
            url = st.secrets.get("API_URL")
        except Exception:  # aucun fichier de secrets (exécution locale)
            url = None
    # Sans barre finale : f"{API_URL}/health" ne doit pas devenir "//health".
    return (url or "http://localhost:8000").rstrip("/")


API_URL = _resolve_api_url()
# Une API mise en veille (Lambda, Container Apps) met plusieurs secondes à répondre.
API_TIMEOUT = 30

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
        res = requests.get(f"{API_URL}/health", timeout=API_TIMEOUT)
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
            }
        res = requests.post(f"{API_URL}/simulate", json=params, timeout=API_TIMEOUT)
        return res.json() if res.status_code == 200 else None
    except:
        return None

def predict_demand(payload):
    try:
        res = requests.post(f"{API_URL}/predict", json=payload, timeout=API_TIMEOUT)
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
    st.sidebar.error(f"🔴 API injoignable : {API_URL}")
    st.sidebar.caption(
        "En local : `uvicorn api.main:app`. En ligne : définir `API_URL` "
        "(secrets Streamlit ou variable d'environnement) sur l'URL de l'API déployée."
    )

# ---------------------------------------------------------
# Page 1 : Aperçu Business
# ---------------------------------------------------------
if page == "📊 Aperçu Business":
    st.title("Impact Business du Modèle ML")
    
    metrics = fetch_simulation_metrics()
    if metrics:
        st.markdown("### Règle de commande : actuelle contre recommandée")
        st.info(metrics["synthese"])
        st.caption(metrics["avertissement"])

        actuelle, recommandee = metrics["regle_actuelle"], metrics["regle_recommandee"]
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-label'>Baisse du coût total</div>
                <div class='metric-value'>{metrics['economie_pct']:.1f} %</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-label'>Taux de rupture (actuel → recommandé)</div>
                <div class='metric-value' style='color:#FFCA28'>{actuelle['taux_rupture_pct']:.1f} % → {recommandee['taux_rupture_pct']:.1f} %</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-label'>Coefficient de commande</div>
                <div class='metric-value' style='color:#FFCA28'>× {metrics['coefficient_actuel']:.2f} → × {metrics['coefficient_recommande']:.2f}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("### Détail par période de test")
        if metrics.get("fold_results"):
            df_folds = pd.DataFrame(metrics["fold_results"]).set_index("fold")
            st.dataframe(df_folds)
            st.bar_chart(df_folds[["taux_rupture_actuel_pct", "taux_rupture_recommande_pct"]])

    else:
        st.warning("Impossible de récupérer les métriques depuis l'API.")


# ---------------------------------------------------------
# Page 2 : Prévision de Demande
# ---------------------------------------------------------
elif page == "🔮 Prévision de Demande":
    st.title("Outil de Prévision Opérationnelle")
    
    tab1, tab2 = st.tabs(["Prédiction Unitaire", "Prédiction en Lot (CSV)"])
    
    with tab1:
        st.markdown(
            "Utilisez ce formulaire pour obtenir la demande prévue et la quantité à commander. "
            "La quantité dépend du coût d'une unité manquante rapporté à celui d'une unité en trop."
        )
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

            st.subheader("Coûts unitaires")
            cc1, cc2 = st.columns(2)
            cout_rupture = cc1.number_input("Coût d'une unité manquante (€)", min_value=0.1, value=15.0)
            cout_stockage = cc2.number_input("Coût d'une unité en trop (€)", min_value=0.1, value=2.0)
                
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
                    "demand_roll30_mean": roll30,
                    "cout_rupture_par_unite": cout_rupture,
                    "cout_stockage_par_unite": cout_stockage,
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
                            <div class='metric-label'>Quantité à commander</div>
                            <div class='metric-value' style='font-size:48px;color:#2196F3;'>{round(result['quantite_a_commander'])} unités</div>
                        </div>
                        """, unsafe_allow_html=True)
                    st.caption(
                        f"Prévision × {result['coefficient_commande']:.2f} : la commande couvre la "
                        f"demande dans {result['niveau_service_cible'] * 100:.1f} % des cas, le niveau "
                        "qui minimise le coût total pour les coûts saisis."
                    )
                        
    with tab2:
        st.markdown("Uploadez un fichier CSV contenant plusieurs lignes pour une prédiction en lot.")
        st.markdown("Le fichier doit contenir les colonnes : `date, category, region, weather, seasonality, discount, epidemic, price_gap, demand_lag1, demand_lag7, demand_lag14, demand_roll7_mean, demand_roll30_mean`. "
                    "Colonnes facultatives : `cout_rupture_par_unite`, `cout_stockage_par_unite` (15 € et 2 € par défaut).")
        
        uploaded_file = st.file_uploader("Choisir un fichier CSV", type="csv")
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            st.write("Aperçu des données :", df.head())
            
            if st.button("Lancer la prédiction en lot"):
                with st.spinner("Calcul en cours..."):
                    try:
                        records = df.to_dict(orient="records")
                        payload = {"predictions": records}
                        res = requests.post(f"{API_URL}/predict_batch", json=payload, timeout=API_TIMEOUT)
                        
                        if res.status_code == 200:
                            data = res.json()
                            st.success(f"{data['count']} prédictions effectuées !")
                            
                            results_df = pd.DataFrame(data['predictions'])
                            st.dataframe(results_df[['date', 'category', 'region', 'demand_rounded', 'quantite_a_commander', 'coefficient_commande']])
                            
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
    st.markdown(
        "Saisissez le coût d'une unité manquante et celui d'une unité en trop : le simulateur "
        "compare la règle de commande actuelle à la règle qui minimise le coût total, sur "
        "360 jours de backtest."
    )
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("### Paramètres")
        marge = st.number_input("Coût d'une unité manquante (€)", min_value=0.1, value=15.0)
        cout = st.number_input("Coût d'une unité en trop (€)", min_value=0.1, value=2.0)
        safety = st.slider("Majoration actuelle de la prévision (%)", 0.0, 1.0, 0.20, step=0.05)

    with col2:
        params = {
            "marge_perdue_par_unite": marge,
            "cout_stockage_par_unite": cout,
            "safety_stock_pct": safety,
        }
        metrics = fetch_simulation_metrics(params)

        if metrics:
            st.markdown("### Résultats de la simulation")
            st.info(metrics["synthese"])

            actuelle, recommandee = metrics["regle_actuelle"], metrics["regle_recommandee"]
            comparaison = pd.DataFrame(
                {
                    "Règle actuelle": [actuelle["coefficient"], actuelle["cout_total_eur"],
                                       actuelle["cout_rupture_eur"], actuelle["cout_stockage_eur"],
                                       actuelle["taux_rupture_pct"]],
                    "Règle recommandée": [recommandee["coefficient"], recommandee["cout_total_eur"],
                                          recommandee["cout_rupture_eur"], recommandee["cout_stockage_eur"],
                                          recommandee["taux_rupture_pct"]],
                },
                index=["Coefficient appliqué à la prévision", "Coût total (€)", "Coût des ruptures (€)",
                       "Coût du stock en trop (€)", "Taux de rupture (%)"],
            )
            st.dataframe(comparaison.style.format("{:,.2f}"))

            mc1, mc2 = st.columns(2)
            mc1.metric("Économie sur la période", f"{metrics['economie_eur']:,.0f} €")
            mc2.metric("Niveau de service visé", f"{metrics['niveau_service_cible'] * 100:.1f} %")
            st.caption(metrics["avertissement"])
        else:
            st.error("Simulation impossible (API indisponible)")
