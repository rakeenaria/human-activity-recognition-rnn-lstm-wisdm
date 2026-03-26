# Human Activity Recognition with RNN and LSTM (WISDM)

A clean portfolio project comparing **RNN vs LSTM** for smartphone-based human activity recognition using the WISDM accelerometer dataset.

## Overview
This project classifies 6 daily activities (`Walking`, `Jogging`, `Upstairs`, `Downstairs`, `Sitting`, `Standing`) from 3-axis accelerometer signals.

Why it matters:
- Supports wearable and health-monitoring applications.
- Demonstrates sequence modeling on real-world sensor data.
- Shows practical architecture tradeoffs (RNN vs LSTM).

## Quick Results
Results are taken from notebook training logs (`202 epochs` per model):

| Model | Best Test Accuracy | Final Test Accuracy |
|------|---------------------|---------------------|
| RNN  | 68.61%              | 30.67%              |
| LSTM | **96.22%**          | **96.17%**          |

Takeaway: LSTM is significantly more stable and accurate for long-range temporal dependencies.

## Demo
### Training Curves
- RNN: `assets/images/output_old.png`
- LSTM: `assets/images/output_adam.png`

![RNN Training Curve](assets/images/output_old.png)
![LSTM Training Curve](assets/images/output_adam.png)

### Alternative Saved Plots
- `assets/images/lstm_old.png`
- `assets/images/lstm_new.png`

## Method
1. Load WISDM train/test CSV.
2. Scale sensor features and encode activity labels.
3. Convert streams into fixed-length windows (`seq_length=60`, stride `2`).
4. Train and evaluate RNN and LSTM with cross-entropy + Adam.
5. Compare loss/accuracy history and final metrics.

## Tech Stack
- Python
- PyTorch
- NumPy
- Pandas
- scikit-learn
- Matplotlib
- TorchMetrics
- tqdm

## How to Run
1. Create and activate a Python environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch notebook:
   ```bash
   jupyter notebook notebooks/wisdm_rnn_lstm.ipynb
   ```
4. Run all cells to reproduce training and evaluation.

## Project Structure
```text
.
├── assets/
│   └── images/
├── data/
│   ├── wisdm_train.csv
│   └── wisdm_test.csv
├── docs/
│   ├── assignment_report.pdf
│   ├── assignment_report.docx
│   └── module_8_rnn_lstm_wisdm.pdf
├── notebooks/
│   └── wisdm_rnn_lstm.ipynb
├── outputs/
├── .gitignore
├── requirements.txt
└── README.md
```

## Contribution
- Designed the end-to-end sequence classification pipeline for WISDM.
- Implemented preprocessing, sequence windowing, and dataloaders.
- Trained and compared RNN and LSTM under the same setup.
- Evaluated and visualized performance trends for model selection.

## Author
Rakeen Aria
