# XAI Hallucination Detection Framework

This repository contains a framework for detecting and quantifying hallucinated reasoning in deep learning image classification models. By leveraging Explainable AI (XAI) techniques like Grad-CAM, the framework analyzes the attribution maps of models like SimpleCNN, ResNet-18, and VGG-16 to determine if a model's prediction is based on relevant object features or irrelevant background artifacts.

## Overview

Deep learning models often achieve high accuracy but can rely on spurious correlations ("shortcuts") rather than genuine semantic features—a phenomenon known as **model hallucination**. This project introduces novel hallucination detection metrics:

- **CBR (Core Bounding Box Ratio):** Evaluates how much of the model's focus is within the actual object's bounding box.
- **ACS (Attribution Concentration Score):** Measures the density and concentration of the attribution map.
- **TS (Topological Score):** Analyzes the connectivity and shape of the activated regions.

## Features

- **Model Architectures:** Supports training and analysis on models including SimpleCNN, ResNet-18, and VGG-16.
- **Dataset:** CIFAR-10 image classification.
- **Explainability:** Built-in Grad-CAM visualizer.
- **Interactive Dashboard:** Streamlit-based dashboard (`dashboard/`) for viewing experimental results, epoch analysis, and metric distribution.
- **Synthetic Log Generation:** Tools for testing tracking pipelines.

## Project Structure

```
.
├── dashboard/               # Streamlit dashboard for visualizations
├── data/                    # Dataset directory (e.g., CIFAR-10)
├── gradcam/                 # XAI feature attribution logic
├── hallucination/           # Metric calculation (CBR, ACS, TS)
├── models/                  # Trained network checkpoints
├── outputs/                 # Output heatmaps and predicted visual results
├── train.py                 # Training loop for base models
├── train_resnet.py          # Specific training pipeline for ResNet architectures
├── analyze_epochs.py        # Epoch-by-epoch analysis script
├── parse_metrics.py         # Utility for parsing experiment results
└── requirements.txt         # Project dependencies
```

## Installation

Ensure you have Python 3.8+ installed. Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Core Dependencies
- `torch >= 2.0.0`
- `torchvision >= 0.15.0`
- `streamlit >= 1.32.0`
- `plotly >= 5.18.0`
- `opencv-python >= 4.8.0`

## Usage

1. **Training a Model**:
   ```bash
   python train.py
   # Or for ResNet
   python train_resnet.py
   ```

2. **Analyzing Epochs & Metrics**:
   ```bash
   python analyze_epochs.py
   ```

3. **Running the Dashboard**:
   ```bash
   streamlit run dashboard/app.py
   ```

## Academic Research

This framework was developed alongside academic research on XAI methodologies and robustness evaluation of CNNs.
