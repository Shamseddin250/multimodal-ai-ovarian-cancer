#!/usr/bin/env python3
"""
Verify the biomarkers dataset for correctness and quality
"""

import pandas as pd
import numpy as np

def verify_dataset():
    print("🔍 VERIFYING BIOMARKERS DATASET")
    print("=" * 60)
    
    # Load dataset
    try:
        df = pd.read_csv('data/biomarkers.csv')
        print("✅ Dataset loaded successfully")
    except Exception as e:
        print(f"❌ Failed to load dataset: {e}")
        return False
    
    # Basic structure checks
    print(f"\n📊 BASIC STRUCTURE:")
    print(f"   Shape: {df.shape}")
    print(f"   Expected: (≥100, 4)")
    print(f"   ✅ Shape requirement met: {df.shape[0] >= 100}")
    
    print(f"   Columns: {list(df.columns)}")
    expected_cols = ['age', 'CA_125', 'BRCA_status', 'label']
    print(f"   Expected: {expected_cols}")
    print(f"   ✅ Columns match: {list(df.columns) == expected_cols}")
    
    # Data type checks
    print(f"\n🔧 DATA TYPES:")
    print(f"   Age: {df.age.dtype} (should be numeric)")
    print(f"   CA_125: {df.CA_125.dtype} (should be numeric)")
    print(f"   BRCA_status: {df.BRCA_status.dtype} (should be int)")
    print(f"   Label: {df.label.dtype} (should be int)")
    
    # Value range checks
    print(f"\n📏 VALUE RANGES:")
    print(f"   Age: {df.age.min():.1f} - {df.age.max():.1f}")
    print(f"   ✅ Age range: {30 <= df.age.min() <= df.age.max() <= 80}")
    
    print(f"   CA_125: {df.CA_125.min():.1f} - {df.CA_125.max():.1f}")
    print(f"   ✅ CA_125 positive: {df.CA_125.min() > 0}")
    
    print(f"   BRCA_status: {sorted(df.BRCA_status.unique())}")
    print(f"   ✅ BRCA_status binary: {set(df.BRCA_status.unique()) == {0, 1}}")
    
    print(f"   Label: {sorted(df.label.unique())}")
    print(f"   ✅ Label binary: {set(df.label.unique()) == {0, 1}}")
    
    # Missing value checks
    print(f"\n🔍 MISSING VALUES:")
    missing_count = df.isnull().sum().sum()
    print(f"   Missing values: {missing_count}")
    print(f"   ✅ No missing values: {missing_count == 0}")
    
    # Distribution checks
    print(f"\n📈 DISTRIBUTIONS:")
    label_counts = df.label.value_counts()
    print(f"   Label distribution: {label_counts.to_dict()}")
    print(f"   ✅ Positive cases: {label_counts[1]} ({label_counts[1]/len(df)*100:.1f}%)")
    
    brca_counts = df.BRCA_status.value_counts()
    print(f"   BRCA_status distribution: {brca_counts.to_dict()}")
    
    # Correlation checks
    print(f"\n🔗 CORRELATIONS:")
    corr = df.corr()
    
    # Label vs CA_125 (should be positive)
    label_ca125_corr = corr.loc['label', 'CA_125']
    print(f"   Label vs CA_125: {label_ca125_corr:.3f}")
    print(f"   ✅ CA_125 higher for label=1: {label_ca125_corr > 0}")
    
    # Label vs BRCA_status (should be positive)
    label_brca_corr = corr.loc['label', 'BRCA_status']
    print(f"   Label vs BRCA_status: {label_brca_corr:.3f}")
    print(f"   ✅ More BRCA+ in label=1: {label_brca_corr > 0}")
    
    # Label vs Age (should be negative - younger for positive)
    label_age_corr = corr.loc['label', 'age']
    print(f"   Label vs Age: {label_age_corr:.3f}")
    print(f"   ✅ Younger age for label=1: {label_age_corr < 0}")
    
    # BRCA_status vs Age (should be negative - BRCA+ younger)
    brca_age_corr = corr.loc['BRCA_status', 'age']
    print(f"   BRCA_status vs Age: {brca_age_corr:.3f}")
    print(f"   ✅ BRCA+ slightly younger: {brca_age_corr < 0}")
    
    # Detailed statistics
    print(f"\n📊 DETAILED STATISTICS:")
    print(f"   Age by label:")
    print(f"     Label=0: {df[df.label==0].age.mean():.1f} ± {df[df.label==0].age.std():.1f}")
    print(f"     Label=1: {df[df.label==1].age.mean():.1f} ± {df[df.label==1].age.std():.1f}")
    print(f"     ✅ Label=1 younger: {df[df.label==1].age.mean() < df[df.label==0].age.mean()}")
    
    print(f"   CA_125 by label:")
    print(f"     Label=0: {df[df.label==0].CA_125.mean():.1f} ± {df[df.label==0].CA_125.std():.1f}")
    print(f"     Label=1: {df[df.label==1].CA_125.mean():.1f} ± {df[df.label==1].CA_125.std():.1f}")
    print(f"     ✅ Label=1 higher CA_125: {df[df.label==1].CA_125.mean() > df[df.label==0].CA_125.mean()}")
    
    print(f"   BRCA_status by label:")
    brca_label0 = df[(df.label==0) & (df.BRCA_status==1)].shape[0] / df[df.label==0].shape[0] * 100
    brca_label1 = df[(df.label==1) & (df.BRCA_status==1)].shape[0] / df[df.label==1].shape[0] * 100
    print(f"     Label=0: {brca_label0:.1f}% BRCA+")
    print(f"     Label=1: {brca_label1:.1f}% BRCA+")
    print(f"     ✅ More BRCA+ in label=1: {brca_label1 > brca_label0}")
    
    # Ready-to-train arrays
    print(f"\n🚀 READY-TO-TRAIN ARRAYS:")
    X = df[['age', 'CA_125', 'BRCA_status']].values
    y = df['label'].values
    print(f"   X shape: {X.shape}")
    print(f"   y shape: {y.shape}")
    print(f"   Feature names: {['age', 'CA_125', 'BRCA_status']}")
    
    print(f"\n" + "=" * 60)
    print("🎯 VERIFICATION SUMMARY:")
    print("=" * 60)
    
    # Count all checks passed
    checks = [
        df.shape[0] >= 100,
        list(df.columns) == expected_cols,
        30 <= df.age.min() <= df.age.max() <= 80,
        df.CA_125.min() > 0,
        set(df.BRCA_status.unique()) == {0, 1},
        set(df.label.unique()) == {0, 1},
        missing_count == 0,
        label_ca125_corr > 0,
        label_brca_corr > 0,
        label_age_corr < 0,
        brca_age_corr < 0,
        df[df.label==1].age.mean() < df[df.label==0].age.mean(),
        df[df.label==1].CA_125.mean() > df[df.label==0].CA_125.mean(),
        brca_label1 > brca_label0
    ]
    
    passed = sum(checks)
    total = len(checks)
    
    print(f"   Checks passed: {passed}/{total}")
    
    if passed == total:
        print("   🎉 ALL CHECKS PASSED! Dataset is ready for training.")
        return True
    else:
        print("   ⚠️  Some checks failed. Please review the dataset.")
        return False

if __name__ == "__main__":
    success = verify_dataset()
    exit(0 if success else 1)
