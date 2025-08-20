#!/usr/bin/env python3
"""
Generate realistic biomarkers dataset for multimodal AI training
Creates age, CA_125, BRCA_status, and label with realistic correlations
"""

import numpy as np
import pandas as pd
import os

def generate_biomarkers_dataset(n_samples=150):
    """
    Generate realistic biomarkers dataset with proper correlations
    
    Parameters:
    - n_samples: Number of samples to generate (default: 150)
    
    Returns:
    - DataFrame with columns: age, CA_125, BRCA_status, label
    """
    
    np.random.seed(42)  # For reproducibility
    
    # Generate base age distribution (30-80 years)
    age = np.random.normal(55, 12, n_samples)
    age = np.clip(age, 30, 80)  # Ensure within range
    
    # Generate labels (0/1) - assume 40% positive cases
    n_positive = int(n_samples * 0.4)
    labels = np.zeros(n_samples)
    labels[:n_positive] = 1
    np.random.shuffle(labels)
    
    # Generate CA_125 values with realistic correlations
    # Higher CA_125 for positive cases (label=1)
    ca_125 = np.zeros(n_samples)
    
    # Normal range: 0-35 U/mL
    # Elevated: 35-200 U/mL
    # High: >200 U/mL
    
    for i in range(n_samples):
        if labels[i] == 1:  # Positive case
            # 70% chance of elevated/high CA_125
            if np.random.random() < 0.7:
                ca_125[i] = np.random.exponential(100) + 35  # Elevated to high
            else:
                ca_125[i] = np.random.normal(25, 8)  # Normal range
        else:  # Negative case
            # 80% chance of normal CA_125
            if np.random.random() < 0.8:
                ca_125[i] = np.random.normal(20, 8)  # Normal range
            else:
                ca_125[i] = np.random.exponential(20) + 20  # Slightly elevated
    
    # Ensure realistic bounds
    ca_125 = np.clip(ca_125, 5, 500)
    
    # Generate BRCA_status (0/1) with correlations
    # More BRCA+ in positive cases
    brca_status = np.zeros(n_samples)
    
    for i in range(n_samples):
        if labels[i] == 1:  # Positive case
            # 60% chance of BRCA+ for positive cases
            brca_status[i] = np.random.binomial(1, 0.6)
        else:  # Negative case
            # 20% chance of BRCA+ for negative cases
            brca_status[i] = np.random.binomial(1, 0.2)
    
    # Adjust age based on BRCA status for positive cases
    # BRCA+ patients slightly younger on average
    for i in range(n_samples):
        if labels[i] == 1 and brca_status[i] == 1:
            # BRCA+ positive cases: reduce age by 5-15 years
            age[i] = max(30, age[i] - np.random.uniform(5, 15))
    
    # Create DataFrame
    df = pd.DataFrame({
        'age': np.round(age, 1),
        'CA_125': np.round(ca_125, 1),
        'BRCA_status': brca_status.astype(int),
        'label': labels.astype(int)
    })
    
    return df

def save_dataset(df, filename='data/biomarkers.csv'):
    """Save dataset to CSV file"""
    
    # Create data directory if it doesn't exist
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    # Save to CSV
    df.to_csv(filename, index=False)
    print(f"Dataset saved to: {filename}")
    
    return filename

def analyze_dataset(df):
    """Analyze and display dataset statistics"""
    
    print("=" * 60)
    print("BIOMARKERS DATASET ANALYSIS")
    print("=" * 60)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Total samples: {len(df)}")
    print(f"Positive cases (label=1): {df['label'].sum()} ({df['label'].mean()*100:.1f}%)")
    print(f"Negative cases (label=0): {(df['label']==0).sum()} ({(df['label']==0).mean()*100:.1f}%)")
    
    print("\n" + "=" * 60)
    print("FEATURE STATISTICS")
    print("=" * 60)
    
    # Age statistics
    print(f"\nAGE (years):")
    print(f"  Overall: {df['age'].mean():.1f} ± {df['age'].std():.1f}")
    print(f"  Label=0: {df[df['label']==0]['age'].mean():.1f} ± {df[df['label']==0]['age'].std():.1f}")
    print(f"  Label=1: {df[df['label']==1]['age'].mean():.1f} ± {df[df['label']==1]['age'].std():.1f}")
    
    # CA_125 statistics
    print(f"\nCA_125 (U/mL):")
    print(f"  Overall: {df['CA_125'].mean():.1f} ± {df['CA_125'].std():.1f}")
    print(f"  Label=0: {df[df['label']==0]['CA_125'].mean():.1f} ± {df[df['label']==0]['CA_125'].std():.1f}")
    print(f"  Label=1: {df[df['label']==1]['CA_125'].mean():.1f} ± {df[df['label']==1]['CA_125'].std():.1f}")
    
    # BRCA status statistics
    print(f"\nBRCA_status:")
    print(f"  Overall: {df['BRCA_status'].mean()*100:.1f}% positive")
    print(f"  Label=0: {df[df['label']==0]['BRCA_status'].mean()*100:.1f}% positive")
    print(f"  Label=1: {df[df['label']==1]['BRCA_status'].mean()*100:.1f}% positive")
    
    print("\n" + "=" * 60)
    print("CORRELATIONS")
    print("=" * 60)
    
    # Calculate correlations
    correlations = df.corr()
    print(f"\nCorrelation matrix:")
    print(correlations.round(3))
    
    print("\n" + "=" * 60)
    print("READY-TO-TRAIN ARRAYS")
    print("=" * 60)
    
    # Prepare ready-to-train arrays
    X = df[['age', 'CA_125', 'BRCA_status']].values
    y = df['label'].values
    
    print(f"X shape: {X.shape} (features: age, CA_125, BRCA_status)")
    print(f"y shape: {y.shape} (labels: 0/1)")
    print(f"Feature names: {['age', 'CA_125', 'BRCA_status']}")
    
    return X, y

if __name__ == "__main__":
    # Generate dataset
    print("Generating realistic biomarkers dataset...")
    df = generate_biomarkers_dataset(n_samples=150)
    
    # Save dataset
    filename = save_dataset(df)
    
    # Analyze dataset
    X, y = analyze_dataset(df)
    
    # Display first few rows
    print(f"\nFirst 10 rows of dataset:")
    print(df.head(10))
    
    print(f"\n✅ Dataset generation complete!")
    print(f"📁 Saved to: {filename}")
    print(f"🔢 Ready-to-train arrays: X.shape={X.shape}, y.shape={y.shape}") 