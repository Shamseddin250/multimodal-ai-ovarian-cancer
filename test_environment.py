#!/usr/bin/env python3
"""
Environment Test Script
Tests if all packages are working correctly
"""

def test_environment():
    print("🧪 Testing Multimodal AI Environment...")
    print("=" * 50)
    
    # Test basic imports
    try:
        import numpy as np
        print("✅ NumPy:", np.__version__)
    except ImportError as e:
        print("❌ NumPy failed:", e)
    
    try:
        import pandas as pd
        print("✅ Pandas:", pd.__version__)
    except ImportError as e:
        print("❌ Pandas failed:", e)
    
    try:
        import sklearn
        print("✅ Scikit-learn:", sklearn.__version__)
    except ImportError as e:
        print("❌ Scikit-learn failed:", e)
    
    try:
        import matplotlib
        print("✅ Matplotlib:", matplotlib.__version__)
    except ImportError as e:
        print("❌ Matplotlib failed:", e)
    
    try:
        import seaborn as sns
        print("✅ Seaborn:", sns.__version__)
    except ImportError as e:
        print("❌ Seaborn failed:", e)
    
    try:
        import plotly
        print("✅ Plotly:", plotly.__version__)
    except ImportError as e:
        print("❌ Plotly failed:", e)
    
    try:
        import skimage
        print("✅ Scikit-image:", skimage.__version__)
    except ImportError as e:
        print("❌ Scikit-image failed:", e)
    
    print("\n" + "=" * 50)
    print("🚀 Testing Deep Learning Frameworks...")
    print("=" * 50)
    
    # Test TensorFlow
    try:
        import tensorflow as tf
        print("✅ TensorFlow:", tf.__version__)
        print("   GPU Available:", len(tf.config.list_physical_devices('GPU')) > 0)
        print("   Hello, TensorFlow! 🎉")
    except ImportError as e:
        print("❌ TensorFlow not available:", e)
        print("   Note: This is expected if you had disk space issues")
    
    # Test PyTorch
    try:
        import torch
        print("✅ PyTorch:", torch.__version__)
        print("   CUDA Available:", torch.cuda.is_available())
        print("   Hello, PyTorch! 🎉")
    except ImportError as e:
        print("❌ PyTorch not available:", e)
    
    print("\n" + "=" * 50)
    print("📊 Environment Test Complete!")
    print("=" * 50)

if __name__ == "__main__":
    test_environment() 