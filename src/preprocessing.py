"""
Preprocessing optimisé pour AeroPredict Pro
Traitement rapide et efficace des données NASA C-MAPSS
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import pickle
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class DataProcessor:
    def __init__(self):
        self.scaler = MinMaxScaler()
        self.sensor_cols = [f's{i}' for i in range(1, 22)]
        
    def generate_simulated_data(self):
        """Génère des données simulées pour démonstration"""
        print("🎲 Génération de données simulées...")
        np.random.seed(42)
        
        n_units = 100
        n_cycles_per_unit = 200
        
        data = []
        for unit_id in range(1, n_units + 1):
            n_cycles = np.random.randint(150, n_cycles_per_unit)
            for cycle in range(1, n_cycles + 1):
                row = {
                    'unit': unit_id,
                    'cycle': cycle,
                    'set1': np.random.randn(),
                    'set2': np.random.randn(),
                    'set3': np.random.randn()
                }
                # Ajout des capteurs avec dégradation
                degradation = cycle / n_cycles
                for i in range(1, 22):
                    row[f's{i}'] = np.random.randn() * (1 + degradation) + 100
                data.append(row)
        
        df = pd.DataFrame(data)
        
        # Calcul du RUL
        max_cycles = df.groupby('unit')['cycle'].max()
        df['RUL'] = df.apply(lambda x: max_cycles[x['unit']] - x['cycle'], axis=1)
        df['RUL'] = np.minimum(df['RUL'], 130)
        
        return df
        
    def load_nasa_data(self, filepath='data/raw/train_FD001.txt'):
        """Charge les données NASA C-MAPSS ou génère des données simulées"""
        try:
            columns = ['unit', 'cycle'] + \
                     ['set1', 'set2', 'set3'] + \
                     self.sensor_cols
            
            df = pd.read_csv(filepath, sep=' ', header=None, names=columns)
            df = df.dropna(axis=1)
            
            max_cycles = df.groupby('unit')['cycle'].max()
            df['RUL'] = df.apply(lambda x: max_cycles[x['unit']] - x['cycle'], axis=1)
            df['RUL'] = np.minimum(df['RUL'], 130)
            
            print(f"✅ Données NASA chargées: {len(df)} observations")
            return df
        except:
            print("⚠️ Dataset NASA non trouvé - Utilisation de données simulées")
            return self.generate_simulated_data()
    
    def engineer_features(self, df):
        """Création de features avancées"""
        print("🔧 Engineering des features...")
        
        # Sélection des top capteurs importants
        important_sensors = ['s2', 's3', 's4', 's7', 's11', 's12', 's15', 's17', 's20', 's21']
        
        for sensor in important_sensors:
            if sensor in df.columns:
                df[f'{sensor}_ma5'] = df.groupby('unit')[sensor].transform(
                    lambda x: x.rolling(5, min_periods=1).mean()
                )
                df[f'{sensor}_std'] = df.groupby('unit')[sensor].transform(
                    lambda x: x.rolling(5, min_periods=1).std()
                ).fillna(0)
        
        # Indicateurs de santé
        sensor_cols_present = [col for col in self.sensor_cols if col in df.columns]
        df['health_indicator'] = df[sensor_cols_present].mean(axis=1)
        df['vibration_level'] = df[['s1', 's2', 's3']].std(axis=1) if 's1' in df.columns else 0
        
        return df
    
    def prepare_for_ml(self, df, test_size=0.2):
        """Prépare les données pour l'entraînement"""
        print("📊 Préparation pour ML...")
        
        # Features à scaler
        feature_cols = [col for col in df.columns 
                       if col not in ['unit', 'cycle', 'RUL']]
        
        # Normalisation
        df[feature_cols] = self.scaler.fit_transform(df[feature_cols])
        
        # Sauvegarde du scaler
        Path('models/saved').mkdir(parents=True, exist_ok=True)
        with open('models/saved/scaler.pkl', 'wb') as f:
            pickle.dump(self.scaler, f)
        
        # Séparation X, y
        X = df[feature_cols].values
        y = df['RUL'].values
        
        # Split train/test par unité
        n_units = df['unit'].nunique()
        train_units = int(n_units * (1 - test_size))
        
        train_mask = df['unit'] <= train_units
        X_train, X_test = X[train_mask], X[~train_mask]
        y_train, y_test = y[train_mask], y[~train_mask]
        
        print(f"✅ Train: {X_train.shape}, Test: {X_test.shape}")
        
        return X_train, X_test, y_train, y_test, feature_cols
    
    def process_pipeline(self):
        """Pipeline complet de traitement"""
        print("\n" + "="*50)
        print("⚙️ PREPROCESSING PIPELINE")
        print("="*50)
        
        df = self.load_nasa_data()
        df = self.engineer_features(df)
        X_train, X_test, y_train, y_test, features = self.prepare_for_ml(df)
        
        # Sauvegarde des données processées
        Path('data/processed').mkdir(parents=True, exist_ok=True)
        processed_data = {
            'X_train': X_train, 'X_test': X_test,
            'y_train': y_train, 'y_test': y_test,
            'features': features, 'df': df
        }
        
        with open('data/processed/processed_data.pkl', 'wb') as f:
            pickle.dump(processed_data, f)
        
        print(f"\n✅ Données sauvegardées dans data/processed/")
        print("="*50 + "\n")
        
        return processed_data

if __name__ == "__main__":
    processor = DataProcessor()
    processor.process_pipeline()
