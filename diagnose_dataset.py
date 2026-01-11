"""
Diagnostic Script: Analyze Dataset Issues
Run this FIRST to understand your data problems
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

from src.dataset import HybridMusicDataset, prepare_dataset_features
from src.dataset_fixes import normalize_genre_labels, analyze_genre_language_overlap

AUDIO_ROOT = 'data/audio'
METADATA_PATH = 'data/lyrics/updated_metadata.csv'


def diagnose_dataset():
    print("="*80)
    print("DATASET DIAGNOSTIC TOOL")
    print("="*80)
    
    # Load dataset
    print("\n[1/5] Loading dataset...")
    dataset = HybridMusicDataset(
        audio_root=AUDIO_ROOT,
        metadata_path=METADATA_PATH,
        sr=22050,
        duration=10,  # Short for quick analysis
        n_mfcc=20
    )
    
    labels = dataset.labels
    languages = dataset.languages
    
    # Issue 1: Genre Label Consistency
    print("\n" + "="*80)
    print("ISSUE 1: GENRE LABEL CONSISTENCY")
    print("="*80)
    
    genre_counts = Counter(labels)
    print(f"\nFound {len(genre_counts)} unique genre labels:")
    for genre, count in sorted(genre_counts.items()):
        print(f"  '{genre}': {count} samples")
    
    # Check for case issues
    lowercase_genres = [g.lower() for g in labels]
    unique_lowercase = set(lowercase_genres)
    
    if len(unique_lowercase) < len(genre_counts):
        print(f"\n⚠ PROBLEM DETECTED!")
        print(f"  Unique genres (case-sensitive): {len(genre_counts)}")
        print(f"  Unique genres (case-insensitive): {len(unique_lowercase)}")
        print(f"  Difference: {len(genre_counts) - len(unique_lowercase)} duplicate genres!")
        
        # Show duplicates
        print(f"\n  Duplicates found:")
        for genre_lower in unique_lowercase:
            variants = [g for g in genre_counts.keys() if g.lower() == genre_lower]
            if len(variants) > 1:
                print(f"    {variants} -> should be one genre")
        
        print(f"\n  ✅ FIX: Use normalize_genre_labels() function")
    else:
        print(f"\n✓ No case inconsistencies found")
    
    # Issue 2: Language-Genre Overlap
    print("\n" + "="*80)
    print("ISSUE 2: LANGUAGE-GENRE OVERLAP")
    print("="*80)
    
    overlap_df = analyze_genre_language_overlap(labels, languages)
    
    # Check if perfectly separated
    mixed_count = 0
    for genre in overlap_df.index:
        bangla = overlap_df.loc[genre, 'Bangla'] if 'Bangla' in overlap_df.columns else 0
        english = overlap_df.loc[genre, 'English'] if 'English' in overlap_df.columns else 0
        if bangla > 0 and english > 0:
            mixed_count += 1
    
    if mixed_count == 0:
        print(f"\n⚠ CRITICAL PROBLEM!")
        print(f"  NO mixed-language genres found!")
        print(f"  Each genre exists in ONLY ONE language")
        print(f"  This makes it a LANGUAGE classification task, not genre clustering")
        print(f"\n  Why this hurts VAE:")
        print(f"    - VAE learns to separate languages (easy)")
        print(f"    - Ignores genre-specific acoustic features (hard)")
        print(f"    - PCA finds language separation faster")
        print(f"\n  ✅ SOLUTIONS:")
        print(f"    1. Get dataset with same genres in both languages")
        print(f"    2. Cluster within each language separately")
        print(f"    3. Use Conditional VAE with language as condition")
    else:
        print(f"\n✓ Found {mixed_count} mixed-language genres")
    
    # Issue 3: Sample Balance
    print("\n" + "="*80)
    print("ISSUE 3: SAMPLE BALANCE")
    print("="*80)
    
    lang_counts = Counter(languages)
    print(f"\nLanguage distribution:")
    for lang, count in lang_counts.items():
        print(f"  {lang}: {count} samples ({count/len(languages)*100:.1f}%)")
    
    # Check balance
    imbalance_ratio = max(lang_counts.values()) / min(lang_counts.values())
    if imbalance_ratio > 1.2:
        print(f"\n⚠ Imbalanced dataset!")
        print(f"  Ratio: {imbalance_ratio:.2f}:1")
        print(f"  ✅ FIX: Use stratified sampling or class weights")
    else:
        print(f"\n✓ Well-balanced dataset")
    
    # Genre balance
    print(f"\nGenre distribution:")
    min_count = min(genre_counts.values())
    max_count = max(genre_counts.values())
    print(f"  Min samples per genre: {min_count}")
    print(f"  Max samples per genre: {max_count}")
    print(f"  Ratio: {max_count/min_count:.2f}:1")
    
    if max_count / min_count > 2:
        print(f"\n⚠ Imbalanced genres!")
        print(f"  ✅ FIX: Use weighted clustering or oversample minority genres")
    else:
        print(f"\n✓ Genres are balanced")
    
    # Issue 4: Feature Quality
    print("\n" + "="*80)
    print("ISSUE 4: FEATURE QUALITY")
    print("="*80)
    
    print("\nExtracting features from 100 random samples...")
    indices = np.random.choice(len(dataset), min(100, len(dataset)), replace=False)
    
    features_list = []
    for idx in indices:
        sample = dataset[int(idx)]
        features_list.append(sample['mfcc'].numpy())
    
    features = np.array(features_list)
    
    # Check for NaN or Inf
    has_nan = np.any(np.isnan(features))
    has_inf = np.any(np.isinf(features))
    
    if has_nan or has_inf:
        print(f"\n⚠ PROBLEM: Invalid features detected!")
        print(f"  NaN values: {has_nan}")
        print(f"  Inf values: {has_inf}")
        print(f"  ✅ FIX: Check audio files for corruption")
    else:
        print(f"\n✓ No invalid features")
    
    # Check feature variance
    feature_std = np.std(features, axis=0)
    low_variance = np.sum(feature_std < 0.01)
    
    if low_variance > 0:
        print(f"\n⚠ {low_variance}/{features.shape[1]} features have very low variance")
        print(f"  ✅ FIX: Consider feature selection or normalization")
    else:
        print(f"\n✓ All features have good variance")
    
    # Issue 5: Recommendations
    print("\n" + "="*80)
    print("RECOMMENDED ACTIONS")
    print("="*80)
    
    print(f"\n1. FIX GENRE LABELS:")
    print(f"   Run: easy_task_improved.py (uses normalized labels)")
    
    if mixed_count == 0:
        print(f"\n2. ADDRESS LANGUAGE SEPARATION:")
        print(f"   Option A: Cluster within each language separately")
        print(f"   Option B: Use language-conditioned VAE (CVAE)")
        print(f"   Option C: Find dataset with shared genres across languages")
    
    print(f"\n3. IMPROVE VAE TRAINING:")
    print(f"   - Increase LATENT_DIM to 64 or 128")
    print(f"   - Train for 100-150 epochs")
    print(f"   - Use learning rate scheduling")
    print(f"   - Try beta-VAE with β=2-4")
    
    print(f"\n4. TRY ALTERNATIVE APPROACHES:")
    print(f"   - Within-language clustering")
    print(f"   - Multi-task learning (genre + language)")
    print(f"   - Conditional VAE")
    
    # Create visualization
    print("\n[5/5] Creating diagnostic plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Genre distribution
    genres_sorted = sorted(genre_counts.items(), key=lambda x: x[1], reverse=True)
    genres_names = [g[0] for g in genres_sorted]
    genres_values = [g[1] for g in genres_sorted]
    
    axes[0, 0].barh(genres_names, genres_values, color='steelblue')
    axes[0, 0].set_title('Genre Distribution', fontweight='bold')
    axes[0, 0].set_xlabel('Number of Samples')
    axes[0, 0].invert_yaxis()
    
    # Language distribution
    axes[0, 1].pie(lang_counts.values(), labels=lang_counts.keys(), 
                   autopct='%1.1f%%', startangle=90)
    axes[0, 1].set_title('Language Distribution', fontweight='bold')
    
    # Genre-Language heatmap
    sns.heatmap(overlap_df, annot=True, fmt='.0f', cmap='YlOrRd', ax=axes[1, 0])
    axes[1, 0].set_title('Genre-Language Overlap', fontweight='bold')
    axes[1, 0].set_xlabel('Language')
    axes[1, 0].set_ylabel('Genre')
    
    # Feature variance
    axes[1, 1].hist(feature_std, bins=30, color='coral', edgecolor='black')
    axes[1, 1].set_title('Feature Variance Distribution', fontweight='bold')
    axes[1, 1].set_xlabel('Standard Deviation')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].axvline(0.01, color='red', linestyle='--', label='Low variance threshold')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig('dataset_diagnosis.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved diagnostic plots to: dataset_diagnosis.png")
    



if __name__ == '__main__':
    diagnose_dataset()