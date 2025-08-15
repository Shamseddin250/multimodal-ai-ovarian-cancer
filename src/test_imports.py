#!/usr/bin/env python3
"""
Test script to verify all installed packages can be imported correctly.
Run this script to ensure your environment is set up properly.
"""

def test_imports():
    """Test importing all major packages."""
    print("Testing package imports...")
    
    try:
        import numpy as np
        print("✓ numpy imported successfully")
        print(f"  Version: {np.__version__}")
    except ImportError as e:
        print(f"✗ numpy import failed: {e}")
    
    try:
        import pandas as pd
        print("✓ pandas imported successfully")
        print(f"  Version: {pd.__version__}")
    except ImportError as e:
        print(f"✗ pandas import failed: {e}")
    
    try:
        import sklearn
        print("✓ scikit-learn imported successfully")
        print(f"  Version: {sklearn.__version__}")
    except ImportError as e:
        print(f"✗ scikit-learn import failed: {e}")
    
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        print("✓ matplotlib imported successfully")
        print(f"  Version: {matplotlib.__version__}")
    except ImportError as e:
        print(f"✗ matplotlib import failed: {e}")
    
    try:
        import seaborn as sns
        print("✓ seaborn imported successfully")
        print(f"  Version: {sns.__version__}")
    except ImportError as e:
        print(f"✗ seaborn import failed: {e}")
    
    try:
        import jupyter
        print("✓ jupyter imported successfully")
        print(f"  Version: {jupyter.__version__ if hasattr(jupyter, '__version__') else 'Unknown'}")
    except ImportError as e:
        print(f"✗ jupyter import failed: {e}")
    
    try:
        import skimage
        print("✓ scikit-image imported successfully")
        print(f"  Version: {skimage.__version__}")
    except ImportError as e:
        print(f"✗ scikit-image import failed: {e}")
    
    try:
        import plotly
        print("✓ plotly imported successfully")
        print(f"  Version: {plotly.__version__}")
    except ImportError as e:
        print(f"✗ plotly import failed: {e}")
    
    try:
        import scipy
        print("✓ scipy imported successfully")
        print(f"  Version: {scipy.__version__}")
    except ImportError as e:
        print(f"✗ scipy import failed: {e}")
    
    print("\n" + "="*50)
    print("Import test completed!")
    print("="*50)

if __name__ == "__main__":
    test_imports() 