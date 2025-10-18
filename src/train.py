"""
Entraînement de modèles ML pour AeroPredict Pro
"""

import numpy as np
import pickle
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except:
    XGB_AVAILABLE = False
    print("⚠️ XGBoost non installé - utilisation de Random Forest uniquement")

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except:
    LGB_AVAILABLE = False

class ModelTrainer:
    def __init__(self):
        self.models = {}
        self.results = {}
        Path('models/saved').mkdir(parents=True, exist_ok=True)
        
    def load_data(self):
        """Charge les données preprocessées"""
        with open('data/processed/processed_data.pkl', 'rb') as f:
            return pickle.load(f)
    
    def train_xgboost(self, X_train, y_train, X_test, y_test):
        """XGBoost"""
        if not XGB_AVAILABLE:
            return None
            
        print("\n🚀 Entraînement XGBoost...")
        
        model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train, verbose=False)
        predictions = model.predict(X_test)
        self.evaluate_model('XGBoost', y_test, predictions)
        self.models['xgboost'] = model
        
        return model
    
    def train_random_forest(self, X_train, y_train, X_test, y_test):
        """Random Forest"""
        print("\n🌲 Entraînement Random Forest...")
        
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        self.evaluate_model('Random Forest', y_test, predictions)
        self.models['random_forest'] = model
        
        return model
    
    def train_lightgbm(self, X_train, y_train, X_test, y_test):
        """LightGBM"""
        if not LGB_AVAILABLE:
            return None
            
        print("\n⚡ Entraînement LightGBM...")
        
        model = lgb.LGBMRegressor(
            n_estimators=100,
            learning_rate=0.1,
            random_state=42,
            force_col_wise=True,
            verbose=-1
        )
        
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        self.evaluate_model('LightGBM', y_test, predictions)
        self.models['lightgbm'] = model
        
        return model
    
    def evaluate_model(self, name, y_true, y_pred):
        """Évalue les performances"""
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        self.results[name] = {
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2
        }
        
        print(f"✅ {name} - RMSE: {rmse:.2f} | MAE: {mae:.2f} | R2: {r2:.3f}")
    
    def save_models(self):
        """Sauvegarde tous les modèles"""
        for name, model in self.models.items():
            with open(f'models/saved/{name}_model.pkl', 'wb') as f:
                pickle.dump(model, f)
        
        with open('models/saved/results.pkl', 'wb') as f:
            pickle.dump(self.results, f)
        
        print("\n💾 Modèles sauvegardés dans models/saved/")
    
    def train_all_models(self):
        """Pipeline complet d'entraînement"""
        print("\n" + "="*50)
        print("🚀 TRAINING PIPELINE")
        print("="*50)
        
        data = self.load_data()
        X_train, X_test = data['X_train'], data['X_test']
        y_train, y_test = data['y_train'], data['y_test']
        
        # Entraînement
        if XGB_AVAILABLE:
            self.train_xgboost(X_train, y_train, X_test, y_test)
        self.train_random_forest(X_train, y_train, X_test, y_test)
        if LGB_AVAILABLE:
            self.train_lightgbm(X_train, y_train, X_test, y_test)
        
        self.save_models()
        
        print("\n🏆 ENTRAÎNEMENT TERMINÉ!")
        print("="*50 + "\n")
        
        return self.results

if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.train_all_models()
