# Mathematical Symbol Classification Project

This project implements a machine learning classifier for recognizing mathematical symbols using computer vision techniques.

## Features

- **Feature Extraction**: 
  - HOG (Histogram of Oriented Gradients)
  - LBP (Local Binary Pattern)
- **Classifiers**: 
  - Support Vector Machine (SVM)
  - Multi-layer Perceptron (MLP)
- **Image Processing**: PIL and scikit-image

## Project Structure

```
├── classifier.py       # Main classification implementation
├── metadata.json      # Dataset metadata
├── 4/                 # Symbol directories containing training images
├── b/
├── cos/
├── i/
├── infty/
├── lim/
├── M/
├── p/
├── sum/
└── y/
```

## Installation

1. Clone this repository
2. Create a virtual environment:
   ```bash
   python -m venv .venv
   ```
3. Activate the virtual environment:
   ```bash
   # Windows
   .venv\Scripts\activate
   
   # macOS/Linux
   source .venv/bin/activate
   ```
4. Install required packages:
   ```bash
   pip install numpy pillow scikit-learn scikit-image
   ```

## Usage

```python
from classifier import first_load, feature_extract

# Load data
loader = first_load("path/to/data", "metadata.json")
images, labels = loader.loading_images()

# Extract features
extractor = feature_extract()
# Use HOG or LBP feature extraction as needed
```

## Requirements

- Python 3.x
- NumPy
- PIL (Pillow)
- scikit-learn
- scikit-image

## License

This project is for educational purposes.