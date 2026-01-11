"""
Dataset fixes to improve clustering performance
"""

def normalize_genre_labels(labels):
    """
    Normalize genre labels to fix capitalization inconsistencies
    
    Args:
        labels: List of genre labels
    
    Returns:
        normalized_labels: List with consistent capitalization
    """
    # Convert all to lowercase first
    normalized = [label.lower() for label in labels]
    
    # Create mapping for standard capitalization
    genre_map = {
        'rock': 'Rock',
        'pop': 'Pop',
        'metal': 'Metal',
        'hiphop': 'Hip-Hop',
        'folk': 'Folk',
        'indie': 'Indie',
        'blues': 'Blues',
        'country': 'Country',
        'disco': 'Disco',
        'jazz': 'Jazz',
        'reggae': 'Reggae'
    }
    
    # Apply mapping
    normalized_labels = [genre_map.get(label, label.capitalize()) for label in normalized]
    
    return normalized_labels


def analyze_genre_language_overlap(labels, languages):
    """
    Analyze if genres are language-specific or mixed
    """
    import pandas as pd
    
    df = pd.DataFrame({'genre': labels, 'language': languages})
    
    print("\n" + "="*80)
    print("GENRE-LANGUAGE OVERLAP ANALYSIS")
    print("="*80)
    
    # Count per genre-language combination
    counts = df.groupby(['genre', 'language']).size().reset_index(name='count')
    pivot = counts.pivot(index='genre', columns='language', values='count').fillna(0)
    
    print("\nSamples per Genre-Language combination:")
    print(pivot)
    
    # Check if genres are language-specific
    print("\nGenre Type:")
    for genre in pivot.index:
        bangla = pivot.loc[genre, 'Bangla'] if 'Bangla' in pivot.columns else 0
        english = pivot.loc[genre, 'English'] if 'English' in pivot.columns else 0
        
        if bangla > 0 and english > 0:
            print(f"  {genre}: MIXED (Bangla: {int(bangla)}, English: {int(english)})")
        elif bangla > 0:
            print(f"  {genre}: Bangla-only ({int(bangla)} samples)")
        else:
            print(f"  {genre}: English-only ({int(english)} samples)")
    
    # Calculate mixing ratio
    mixed_genres = 0
    total_genres = len(pivot)
    
    for genre in pivot.index:
        bangla = pivot.loc[genre, 'Bangla'] if 'Bangla' in pivot.columns else 0
        english = pivot.loc[genre, 'English'] if 'English' in pivot.columns else 0
        if bangla > 0 and english > 0:
            mixed_genres += 1
    
    print(f"\nMixed genres: {mixed_genres}/{total_genres} ({mixed_genres/total_genres*100:.1f}%)")
    print("="*80)
    
    return pivot


def recommend_clustering_params(n_genres, n_samples):
    """
    Recommend optimal clustering parameters
    """
    print("\n" + "="*80)
    print("RECOMMENDED CLUSTERING PARAMETERS")
    print("="*80)
    
    print(f"\nDataset info:")
    print(f"  Total samples: {n_samples}")
    print(f"  Unique genres: {n_genres}")
    
    print(f"\nRecommended parameters:")
    print(f"  N_CLUSTERS: {n_genres} (match number of genres)")
    print(f"  LATENT_DIM: {min(64, n_genres * 4)} (4x number of clusters)")
    print(f"  EPOCHS: {max(50, n_samples // 30)} (based on dataset size)")
    print(f"  BATCH_SIZE: {min(64, n_samples // 30)}")
    
    if n_samples < 500:
        print("\n⚠ WARNING: Small dataset - results may be unstable")
        print("  Consider: Data augmentation or using simpler models")
    
    print("="*80)


def print_improvement_recommendations(vae_metrics, pca_metrics):
    """
    Print specific recommendations based on results
    """
    print("\n" + "="*80)
    print("IMPROVEMENT RECOMMENDATIONS")
    print("="*80)
    
    # Check if PCA significantly better
    if pca_metrics['adjusted_rand_score'] > vae_metrics['adjusted_rand_score'] + 0.1:
        print("\n⚠ PCA outperforms VAE significantly!")
        print("  Recommendations:")
        print("    1. FIX GENRE LABELS - Check for capitalization issues")
        print("    2. INCREASE EPOCHS - Train VAE longer (100-150 epochs)")
        print("    3. TUNE LATENT DIM - Try 64 or 128 instead of 32")
        print("    4. ADD REGULARIZATION - Adjust beta parameter")
        print("    5. USE LEARNING RATE SCHEDULING - Start at 1e-3, decay to 1e-4")
    
    # Check if results are random
    if vae_metrics['adjusted_rand_score'] < 0.05:
        print("\n⚠ Clustering performance is near-random!")
        print("  Possible causes:")
        print("    1. Genres are language-specific (no acoustic similarity)")
        print("    2. Features don't capture genre differences")
        print("    3. Model hasn't converged")
        print("  Solutions:")
        print("    1. Normalize genre labels (fix capitalization)")
        print("    2. Try different features (chroma, spectral contrast)")
        print("    3. Increase model capacity (more layers/neurons)")
        print("    4. Train much longer (150-200 epochs)")
    
    # Check language separation
    if 'svm_accuracy' in pca_metrics and pca_metrics.get('svm_accuracy', 0) > 0.9:
        print("\n⚠ Perfect language separation detected!")
        print("  This means:")
        print("    - Each genre exists in ONLY ONE language")
        print("    - This is a language classification task, not genre clustering")
        print("    - VAE learns language instead of genre")
        print("  Solutions:")
        print("    1. Get mixed-language dataset (same genres in both languages)")
        print("    2. Focus on within-language genre clustering")
        print("    3. Use language-conditioned VAE (CVAE)")
    
    print("="*80)