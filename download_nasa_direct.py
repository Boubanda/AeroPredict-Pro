#!/usr/bin/env python3
"""
Télécharge les VRAIES données NASA C-MAPSS
Sans dépendre de wget (qui n'est pas toujours dispo sur Mac)
"""

import urllib.request
import ssl
from pathlib import Path

# Ignorer les certificats SSL (pour Zenodo)
ssl._create_default_https_context = ssl._create_unverified_context

def download_nasa_data():
    """Télécharge les vrais fichiers NASA"""
    
    data_dir = Path('data/raw')
    data_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("📥 TÉLÉCHARGEMENT DES VRAIES DONNÉES NASA C-MAPSS")
    print("=" * 70)
    
    # URLs directes (source : Zenodo - Archive officielle)
    files = {
        'train_FD001.txt': 'https://zenodo.org/record/3997424/files/train_FD001.txt',
        'test_FD001.txt': 'https://zenodo.org/record/3997424/files/test_FD001.txt',
        'RUL_FD001.txt': 'https://zenodo.org/record/3997424/files/RUL_FD001.txt'
    }
    
    for filename, url in files.items():
        filepath = data_dir / filename
        
        # Si le fichier existe déjà, vérifier sa taille
        if filepath.exists():
            size_mb = filepath.stat().st_size / (1024 * 1024)
            print(f"✅ {filename} existe ({size_mb:.1f} MB) - Vérification...")
            
            # Vérifier les tailles minimales attendues
            min_sizes = {
                'train_FD001.txt': 5,  # Au moins 5 MB
                'test_FD001.txt': 2,   # Au moins 2 MB
                'RUL_FD001.txt': 0.01  # Au moins 10 KB
            }
            
            if size_mb > min_sizes.get(filename, 0):
                print(f"   ✅ Taille correcte - Skip")
                continue
            else:
                print(f"   ❌ Taille incorrecte ({size_mb} MB < {min_sizes.get(filename, 0)} MB)")
                print(f"   Suppression et retéléchargement...")
                filepath.unlink()
        
        print(f"\n⬇️  Téléchargement {filename}...")
        print(f"    URL: {url}")
        
        try:
            # Télécharger avec barre de progression
            def download_progress(block_num, block_size, total_size):
                downloaded = block_num * block_size
                percent = min(downloaded * 100 / total_size, 100)
                print(f"    Progression: {percent:.1f}% ({downloaded / (1024*1024):.1f} MB)", end='\r')
            
            urllib.request.urlretrieve(url, filepath, reporthook=download_progress)
            
            size_mb = filepath.stat().st_size / (1024 * 1024)
            print(f"\n✅ {filename} téléchargé ({size_mb:.1f} MB)")
            
        except Exception as e:
            print(f"\n❌ Erreur pour {filename}: {e}")
            if filepath.exists():
                filepath.unlink()
    
    print("\n" + "=" * 70)
    print("✅ TÉLÉCHARGEMENT TERMINÉ!")
    print("=" * 70)
    
    # Vérifier les fichiers
    print("\n📂 Vérification des fichiers:")
    for filename in files.keys():
        filepath = data_dir / filename
        if filepath.exists():
            size_kb = filepath.stat().st_size / 1024
            print(f"   ✅ {filename}: {size_kb:.0f} KB")
        else:
            print(f"   ❌ {filename}: MANQUANT")
    
    print("\n" + "=" * 70)
    print("💡 Prochaines étapes:")
    print("   1. python src/preprocessing.py")
    print("   2. python src/train.py")
    print("   3. streamlit run app.py")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    download_nasa_data()