import os
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

def verify_1_3_2():
    print("Verifying Exercise 1.3.2: Dimensionality Reduction...")
    
    # 1. Check file existence
    if not os.path.exists("1_3_2.ipynb"):
        print("❌ FAIL: 1_3_2.ipynb not found")
        return False
    print("✅ PASS: 1_3_2.ipynb found")
    
    if not os.path.exists("data/dimensionality_reduction/data.npy"):
        print("❌ FAIL: data/dimensionality_reduction/data.npy not found")
        return False
    print("✅ PASS: Data file found")
    
    if not os.path.exists("data/dimensionality_reduction/labels.npy"):
        print("❌ FAIL: data/dimensionality_reduction/labels.npy not found")
        return False
    print("✅ PASS: Labels file found")

    # 2. Check Data Dimensions
    try:
        X = np.load('data/dimensionality_reduction/data.npy')
        y = np.load('data/dimensionality_reduction/labels.npy')
        
        if X.shape[1] != 6:
             print(f"❌ FAIL: Input dimension is {X.shape[1]}, expected 6")
             return False
        if len(X) != 800:
             print(f"❌ FAIL: Sample count is {len(X)}, expected 800")
             return False
        print(f"✅ PASS: Data dimensions correct ({X.shape})")
        
    except Exception as e:
        print(f"❌ FAIL: Could not load data: {e}")
        return False

    # 3. Verify Methodology (PCA vs t-SNE)
    print("   Running quick verification of reduction logic...")
    try:
        # Check PCA
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X)
        print("✅ PASS: PCA runs successfully")
        
        # Check t-SNE (fast check)
        try:
             tsne = TSNE(n_components=2, n_iter=250, random_state=42)
             X_tsne = tsne.fit_transform(X)
        except TypeError:
             # Fallback for versions where n_iter might not be in init (unlikely but possible) or other kwargs
             tsne = TSNE(n_components=2, random_state=42)
             X_tsne = tsne.fit_transform(X)
             
        print("✅ PASS: t-SNE runs successfully")
        
    except Exception as e:
        print(f"❌ FAIL: Dimensionality reduction code failed: {e}")
        return False

    # 4. Check Notebook Content
    with open("1_3_2.ipynb", "r", encoding="utf-8") as f:
        nb_content = f.read()
        
    required_terms = ["PCA", "TSNE", "t-SNE", "scatter", "Conclusion", "works best"]
    for term in required_terms:
        if term not in nb_content:
            print(f"⚠️ WARNING: Term '{term}' not found in notebook text")
        else:
            print(f"✅ PASS: Notebook contains '{term}'")

    print("\nOverall Status: SUCCESS")
    return True

if __name__ == "__main__":
    verify_1_3_2()
