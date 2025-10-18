"""
AeroPredict Pro - Dashboard Professionnel de Maintenance Prédictive
Interface Streamlit robuste pour prédictions RUL moteurs d'avion
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import pickle
from pathlib import Path
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Configuration Streamlit
st.set_page_config(
    page_title="AeroPredict Pro ✈️",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS professionnel
st.markdown("""
<style>
    .metric-header {
        color: #1f77b4;
        font-weight: bold;
        font-size: 1.3em;
    }
    .alert-critical {
        background-color: #ff4444;
        color: white;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    .alert-warning {
        background-color: #ffaa00;
        color: white;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    .alert-success {
        background-color: #00cc88;
        color: white;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    .info-box {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)


class AeroPredictDashboard:
    """Dashboard interactif pour maintenance prédictive"""
    
    def __init__(self):
        """Initialise le dashboard"""
        self.models = {}
        self.results = {}
        self.scaler = None
        self.X_test = None
        self.y_test = None
        self.load_all_data()
    
    def load_all_data(self):
        """Charge tous les modèles et données nécessaires"""
        models_dir = Path('models/saved')
        processed_dir = Path('data/processed')
        
        # Charger les modèles
        for model_name in ['xgboost', 'random_forest', 'lightgbm']:
            model_file = models_dir / f'{model_name}_model.pkl'
            if model_file.exists():
                with open(model_file, 'rb') as f:
                    self.models[model_name] = pickle.load(f)
        
        # Charger les résultats
        results_file = models_dir / 'results.pkl'
        if results_file.exists():
            with open(results_file, 'rb') as f:
                self.results = pickle.load(f)
        
        # Charger le scaler
        scaler_file = processed_dir / 'scaler.pkl'
        if scaler_file.exists():
            with open(scaler_file, 'rb') as f:
                self.scaler = pickle.load(f)
        
        # Charger les données de test
        x_test_file = processed_dir / 'X_test.npy'
        y_test_file = processed_dir / 'y_test.npy'
        
        if x_test_file.exists() and y_test_file.exists():
            self.X_test = np.load(x_test_file)
            self.y_test = np.load(y_test_file)
    
    def is_ready(self):
        """Vérifie que tout est chargé"""
        return (len(self.models) > 0 and 
                self.X_test is not None and 
                self.y_test is not None)
    
    def get_model_predictions(self, model_name, X=None):
        """Retourne les prédictions d'un modèle"""
        if X is None:
            X = self.X_test
        
        if model_name not in self.models:
            return None
        
        return self.models[model_name].predict(X)
    
    def create_header(self):
        """En-tête du dashboard"""
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown("""
            <h1 style='text-align: center; color: #1f77b4; font-size: 2.5em;'>
                ✈️ AeroPredict Pro
            </h1>
            <p style='text-align: center; color: #666; font-size: 1em;'>
                Maintenance Prédictive IA pour Moteurs d'Avion
            </p>
            """, unsafe_allow_html=True)
        st.markdown("---")
    
    def display_overview_metrics(self):
        """Affiche les métriques générales"""
        st.subheader("📊 Vue d'ensemble des Performances")
        
        col1, col2, col3, col4 = st.columns(4)
        
        if self.results:
            best_r2 = max([self.results[m]['R2'] for m in self.results.keys() 
                          if m != 'predictions'], default=0)
            avg_rmse = np.mean([self.results[m]['RMSE'] for m in self.results.keys() 
                               if m != 'predictions']) if self.results else 0
            
            with col1:
                st.metric("🎯 Meilleur R²", f"{best_r2:.3f}")
            
            with col2:
                st.metric("📈 RMSE Moyen", f"{avg_rmse:.2f}")
            
            with col3:
                st.metric("🤖 Modèles", len(self.models))
            
            with col4:
                st.metric("📊 Samples Test", len(self.y_test) if self.y_test is not None else 0)
    
    def display_models_comparison(self):
        """Tableau comparatif des modèles"""
        st.subheader("📊 Comparaison des Modèles")
        
        if not self.results:
            st.warning("Aucun résultat disponible. Entraîne d'abord le modèle.")
            return
        
        comparison_data = []
        for model_name in self.models.keys():
            if model_name in self.results:
                comparison_data.append({
                    'Modèle': model_name.upper(),
                    'RMSE': f"{self.results[model_name]['RMSE']:.2f}",
                    'MAE': f"{self.results[model_name]['MAE']:.2f}",
                    'R²': f"{self.results[model_name]['R2']:.3f}"
                })
        
        if comparison_data:
            df_comparison = pd.DataFrame(comparison_data)
            st.dataframe(df_comparison, use_container_width=True, hide_index=True)
        else:
            st.info("Aucun modèle entraîné trouvé.")
    
    def create_performance_charts(self):
        """Crée les graphiques de performance"""
        if not self.models or not self.results:
            st.warning("Données insuffisantes pour créer les graphiques.")
            return
        
        col1, col2 = st.columns(2)
        
        with col1:
            # R² Comparison
            r2_scores = {name: self.results[name]['R2'] for name in self.models.keys()}
            fig_r2 = go.Figure(data=[
                go.Bar(
                    x=list(r2_scores.keys()),
                    y=list(r2_scores.values()),
                    marker_color=['#1f77b4', '#ff7f0e', '#2ca02c']
                )
            ])
            fig_r2.update_layout(
                title="R² Scores par Modèle",
                yaxis_title="R² Score",
                xaxis_title="Modèle",
                height=400,
                showlegend=False
            )
            st.plotly_chart(fig_r2, use_container_width=True)
        
        with col2:
            # RMSE Comparison
            rmse_scores = {name: self.results[name]['RMSE'] for name in self.models.keys()}
            fig_rmse = go.Figure(data=[
                go.Bar(
                    x=list(rmse_scores.keys()),
                    y=list(rmse_scores.values()),
                    marker_color=['#d62728', '#9467bd', '#8c564b']
                )
            ])
            fig_rmse.update_layout(
                title="RMSE par Modèle",
                yaxis_title="RMSE",
                xaxis_title="Modèle",
                height=400,
                showlegend=False
            )
            st.plotly_chart(fig_rmse, use_container_width=True)
    
    def show_predictions_analysis(self):
        """Analyse des prédictions vs réalité"""
        st.subheader("🎯 Analyse des Prédictions")
        
        if not self.models or self.X_test is None:
            st.warning("Données insuffisantes.")
            return
        
        model_choice = st.selectbox("Sélectionne un modèle:", list(self.models.keys()))
        
        col1, col2, col3 = st.columns(3)
        
        # Obtenir les prédictions
        y_pred = self.get_model_predictions(model_choice)
        
        if y_pred is not None:
            rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
            mae = mean_absolute_error(self.y_test, y_pred)
            r2 = r2_score(self.y_test, y_pred)
            
            with col1:
                st.metric("RMSE", f"{rmse:.2f}")
            with col2:
                st.metric("MAE", f"{mae:.2f}")
            with col3:
                st.metric("R²", f"{r2:.3f}")
        
        st.markdown("---")
        
        # Graphique Réel vs Prédit (premiers 500)
        st.subheader("Prédictions vs Réalité (premiers 500 samples)")
        
        if y_pred is not None:
            fig_pred = go.Figure()
            
            fig_pred.add_trace(go.Scatter(
                y=self.y_test[:500],
                mode='markers',
                name='Réel',
                marker=dict(size=4, color='#1f77b4', opacity=0.7)
            ))
            
            fig_pred.add_trace(go.Scatter(
                y=y_pred[:500],
                mode='markers',
                name='Prédit',
                marker=dict(size=4, color='#ff7f0e', opacity=0.7)
            ))
            
            fig_pred.update_layout(
                title="RUL: Réel vs Prédit",
                yaxis_title="RUL (cycles)",
                xaxis_title="Index Sample",
                height=400,
                hovermode='x unified'
            )
            
            st.plotly_chart(fig_pred, use_container_width=True)
    
    def show_error_analysis(self):
        """Analyse des erreurs"""
        st.subheader("📊 Distribution des Erreurs")
        
        if not self.models or self.X_test is None:
            st.warning("Données insuffisantes.")
            return
        
        model_choice = st.selectbox("Modèle pour l'analyse:", list(self.models.keys()), key="error_model")
        
        y_pred = self.get_model_predictions(model_choice)
        
        if y_pred is not None:
            errors = y_pred - self.y_test
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Distribution des erreurs
                fig_error = go.Figure(data=[
                    go.Histogram(
                        x=errors,
                        nbinsx=50,
                        marker_color='#1f77b4',
                        name='Erreur'
                    )
                ])
                fig_error.update_layout(
                    title="Distribution des Erreurs",
                    xaxis_title="Erreur (cycles)",
                    yaxis_title="Fréquence",
                    height=400
                )
                st.plotly_chart(fig_error, use_container_width=True)
            
            with col2:
                # Box plot des erreurs
                fig_box = go.Figure(data=[
                    go.Box(y=errors, name='Erreurs', marker_color='#2ca02c')
                ])
                fig_box.update_layout(
                    title="Box Plot des Erreurs",
                    yaxis_title="Erreur (cycles)",
                    height=400
                )
                st.plotly_chart(fig_box, use_container_width=True)
            
            # Statistiques
            st.markdown("### Statistiques des Erreurs")
            stats_col1, stats_col2, stats_col3, stats_col4 = st.columns(4)
            
            with stats_col1:
                st.metric("Erreur Moyenne", f"{errors.mean():.2f}")
            with stats_col2:
                st.metric("Écart-Type", f"{errors.std():.2f}")
            with stats_col3:
                st.metric("Min", f"{errors.min():.2f}")
            with stats_col4:
                st.metric("Max", f"{errors.max():.2f}")
    
    def show_data_info(self):
        """Informations sur les données"""
        st.subheader("📋 Informations sur les Données")
        
        if self.X_test is None or self.y_test is None:
            st.warning("Données non disponibles.")
            return
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Données de Test")
            st.write(f"**Nombre de samples:** {len(self.X_test)}")
            st.write(f"**Nombre de features:** {self.X_test.shape[1]}")
            st.write(f"**RUL Min:** {self.y_test.min():.1f} cycles")
            st.write(f"**RUL Max:** {self.y_test.max():.1f} cycles")
            st.write(f"**RUL Moyen:** {self.y_test.mean():.1f} cycles")
            st.write(f"**RUL Médian:** {np.median(self.y_test):.1f} cycles")
        
        with col2:
            st.markdown("### Distribution du RUL")
            fig_dist = go.Figure(data=[
                go.Histogram(
                    x=self.y_test,
                    nbinsx=50,
                    marker_color='#2ca02c',
                    name='RUL'
                )
            ])
            fig_dist.update_layout(
                title="Distribution du RUL Test",
                xaxis_title="RUL (cycles)",
                yaxis_title="Fréquence",
                height=350
            )
            st.plotly_chart(fig_dist, use_container_width=True)
    
    def run(self):
        """Lance le dashboard"""
        if not self.is_ready():
            st.error("❌ Erreur: Les modèles ou données ne sont pas disponibles.")
            st.info("Assure-toi d'avoir exécuté:")
            st.code("python src/preprocessing.py\npython src/train.py")
            return
        
        self.create_header()
        
        # Sidebar Navigation
        with st.sidebar:
            st.header("📍 Navigation")
            page = st.radio(
                "Sélectionne une page:",
                ["🏠 Dashboard", "📊 Performance", "🎯 Prédictions", "📋 Données"]
            )
            
            st.markdown("---")
            st.markdown("### ℹ️ Infos")
            st.write(f"✅ Modèles chargés: {len(self.models)}")
            st.write(f"✅ Samples test: {len(self.y_test)}")
            st.write(f"✅ Features: {self.X_test.shape[1]}")
        
        # Pages
        if page == "🏠 Dashboard":
            self.display_overview_metrics()
            st.markdown("---")
            self.display_models_comparison()
            st.markdown("---")
            self.create_performance_charts()
        
        elif page == "📊 Performance":
            self.show_error_analysis()
        
        elif page == "🎯 Prédictions":
            self.show_predictions_analysis()
        
        elif page == "📋 Données":
            self.show_data_info()
        
        # Footer
        st.markdown("---")
        st.markdown("""
        <div style='text-align: center; color: #888; font-size: 0.9em;'>
        <small>AeroPredict Pro © 2024 | Maintenance Prédictive IA</small>
        </div>
        """, unsafe_allow_html=True)


# Lancement
if __name__ == "__main__":
    dashboard = AeroPredictDashboard()
    dashboard.run()