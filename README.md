# Multimodal AI Project


## 📎 Submission Links (Google Drive)
- **Main Drive Folder:(https://drive.google.com/drive/folders/1Nwe0Fz-nehVQHVyswZWCI9w0NlThhKRS?usp=sharing)






This project is set up for multimodal AI research and development, including data analysis, machine learning, and visualization.

## Project Structure

```
multimodal-ai/
├── data/           # Data files and datasets
├── src/            # Source code and scripts
├── reports/        # Analysis reports and documentation
├── figures/        # Generated plots and visualizations
├── notebook/       # Jupyter notebooks
├── .venv/          # Virtual environment
├── requirements.txt # Python dependencies
└── README.md       # This file
```

## Setup Instructions

### 1. Create Virtual Environment
```bash
python -m venv .venv
```

### 2. Activate Virtual Environment
**Windows:**
```bash
.venv\Scripts\activate
```

**Linux/Mac:**
```bash
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

## Installed Packages

- **Data Science**: numpy, pandas, scikit-learn, scipy
- **Visualization**: matplotlib, seaborn, plotly
- **Image Processing**: scikit-image, pillow, imageio, tifffile
- **Jupyter**: jupyter, jupyterlab, notebook
- **Machine Learning**: scikit-learn (with additional ML libraries)

## Note on TensorFlow

TensorFlow installation was attempted but failed due to insufficient disk space. To install TensorFlow later:

```bash
pip install tensorflow==2.15.0
```

Or alternatively, you can use PyTorch:
```bash
pip install torch torchvision torchaudio
```

## Getting Started

1. Activate the virtual environment
2. Launch Jupyter: `jupyter lab` or `jupyter notebook`
3. Start working in the `notebook/` directory
4. Store your data in the `data/` directory
5. Save generated figures in the `figures/` directory
6. Write reports in the `reports/` directory

## Usage Examples

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import plotly.express as px
from skimage import io, filters
``` 
