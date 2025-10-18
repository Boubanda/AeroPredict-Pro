#!/usr/bin/env python3
"""
Script de téléchargement du dataset NASA C-MAPSS
Avec fallback: Génération de données synthétiques si téléchargement échoue
"""

import os
import urllib.request
import numpy as np
import pandas as pd
from pathlib import Path

def download_nasa_dataset():
    """Essaie de télécharger le dataset NASA de plusieurs sources"""
    
    # Créer le répertoire
    data_dir = Path('data/raw')
    data_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("📥 TÉLÉCHARGEMENT DATASET NASA C-MAPSS")
    print("=" * 60)
    
    # Plusieurs sources possibles
    urls_sources = {
        'train_FD001.txt': [
            'https://ti.arc.nasa.gov/c3data/phm08_challenge_dataset.zip',
            'https://phm-datasets.s3.amazonaws.com/NASA/CMAPSS/train_FD001.txt'
        ],
        'test_FD001.txt': [
            'https://phm-datasets.s3.amazonaws.com/NASA/CMAPSS/test_FD001.txt'
        ],
        'RUL_FD001.txt': [
            'https://phm-datasets.s3.amazonaws.com/NASA/CMAPSS/RUL_FD001.txt'
        ]
    }
    
    all_downloaded = True
    
    for filename, urls in urls_sources.items():
        file_path = data_dir / filename
        
        if file_path.exists():
            size_mb = os.path.getsize(file_path) / (1024 * 1024)
            print(f"✅ {filename} existe déjà ({size_mb:.1f} MB) - Skip")
            continue
        
        success = False
        for url in urls:
            try:
                print(f"\n⬇️  Tentative 1: {filename}")
                print(f"    URL: {url}")
                urllib.request.urlretrieve(url, file_path, timeout=10)
                size_mb = os.path.getsize(file_path) / (1024 * 1024)
                print(f"✅ {filename} téléchargé ({size_mb:.1f} MB)")
                success = True
                break
            except Exception as e:
                print(f"⚠️  Erreur: {type(e).__name__}")
        
        if not success:
            all_downloaded = False
            print(f"❌ Impossible de télécharger {filename}")
    
    if not all_downloaded:
        print("\n" + "=" * 60)
        print("⚠️  TÉLÉCHARGEMENT PARTIEL - GÉNÉRATION DE DONNÉES SYNTHÉTIQUES")
        print("=" * 60)
        generate_synthetic_data(data_dir)
    else:
        print("\n✅ Tous les fichiers téléchargés!")
    
    print("\n" + "=" * 60)
    print("✅ PRÊT POUR LE PREPROCESSING")
    print("=" * 60)


def generate_synthetic_data(data_dir):
    """Génère des données synthétiques réalistes pour tester le pipeline"""
    
    print("\n🎲 Génération de données synthétiques réalistes...")
    
    np.random.seed(42)
    
    # Paramètres réalistes
    n_units_train = 100
    n_units_test = 100
    max_cycles = 300
    n_sensors = 21
    
    # ===== DONNÉES D'ENTRAÎNEMENT =====
    print("   📊 Génération données TRAIN...")
    train_data = []
    
    for unit_id in range(1, n_units_train + 1):
        # Cycles aléatoires pour ce moteur (150-350)
        n_cycles = np.random.randint(150, 350)
        
        for cycle in range(1, n_cycles + 1):
            # Dégradation réaliste (commence faible, augmente avec le temps)
            degradation_factor = (cycle / n_cycles) ** 1.5
            
            # Settings (opérationnels) - constants pour chaque moteur
            set1 = np.random.normal(42, 1)
            set2 = np.random.normal(9800, 200)
            set3 = np.random.normal(10, 0.5)
            
            # Capteurs (diminuent avec la dégradation)
            sensors = []
            for i in range(n_sensors):
                # Base du capteur + dégradation + bruit
                base = 350 + i * 10
                degradation = degradation_factor * np.random.normal(5, 2)
                noise = np.random.normal(0, 1)
                sensor_value = base - degradation + noise
                sensors.append(sensor_value)
            
            # Ligne: unit, cycle, set1, set2, set3, s1, ..., s21
            row = [unit_id, cycle, set1, set2, set3] + sensors
            train_data.append(row)
    
    # Sauvegarder TRAIN
    train_df = pd.DataFrame(train_data)
    train_path = data_dir / 'train_FD001.txt'
    train_df.to_csv(train_path, sep=' ', header=False, index=False)
    print(f"✅ train_FD001.txt créé ({len(train_data)} samples)")
    
    # ===== DONNÉES DE TEST =====
    print("   📊 Génération données TEST...")
    test_data = []
    rul_values = []
    
    for unit_id in range(1, n_units_test + 1):
        # Cycles aléatoires pour ce moteur
        n_cycles_test = np.random.randint(100, 200)
        
        # Générer le RUL réel (cycles restants jusqu'à la panne)
        true_rul = np.random.randint(20, 130)
        rul_values.append(true_rul)
        
        for cycle in range(1, n_cycles_test + 1):
            # Dégradation avancée (test commence tard)
            degradation_factor = ((cycle + n_cycles_test) / (n_cycles_test + 100)) ** 1.5
            
            # Settings
            set1 = np.random.normal(42, 1)
            set2 = np.random.normal(9800, 200)
            set3 = np.random.normal(10, 0.5)
            
            # Capteurs avec dégradation plus avancée
            sensors = []
            for i in range(n_sensors):
                base = 350 + i * 10
                degradation = degradation_factor * np.random.normal(8, 3)
                noise = np.random.normal(0, 1)
                sensor_value = base - degradation + noise
                sensors.append(sensor_value)
            
            row = [unit_id, cycle, set1, set2, set3] + sensors
            test_data.append(row)
    
    # Sauvegarder TEST
    test_df = pd.DataFrame(test_data)
    test_path = data_dir / 'test_FD001.txt'
    test_df.to_csv(test_path, sep=' ', header=False, index=False)
    print(f"✅ test_FD001.txt créé ({len(test_data)} samples)")
    
    # Sauvegarder RUL
    rul_path = data_dir / 'RUL_FD001.txt'
    with open(rul_path, 'w') as f:
        for rul in rul_values:
            f.write(f"{rul}\n")
    print(f"✅ RUL_FD001.txt créé ({len(rul_values)} valeurs)")
    
    print("\n" + "=" * 60)
    print("🎲 DONNÉES SYNTHÉTIQUES RÉALISTES GÉNÉRÉES")
    print("=" * 60)
    print(f"   Train: {len(train_data)} observations ({n_units_train} moteurs)")
    print(f"   Test: {len(test_data)} observations ({n_units_test} moteurs)")
    print(f"   RUL: {len(rul_values)} valeurs (20-130 cycles)")
    print("=" * 60)
    print("\n⚠️  NOTE: Ces données sont synthétiques pour le testing")
    print("   Pour les vrais résultats, télécharge le vrai dataset NASA")


if __name__ == "__main__":
    download_nasa_dataset()