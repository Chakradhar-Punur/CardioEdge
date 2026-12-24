# CardioEdge

Efficient and Robust ECG Arrhythmia Classification for Wearable Edge Deployment

## Overview

CardioEdge is an end-to-end deep learning pipeline for ECG arrhythmia classification designed for real-world wearable healthcare deployment. The project uses 1D Convolutional Neural Networks (CNNs) trained on the MIT-BIH Arrhythmia Dataset and focuses on realistic patient-wise evaluation, robustness under wearable ECG noise conditions, and lightweight edge deployment optimization.

The system also includes a real-time Streamlit dashboard supporting ECG visualization, live inference, confidence estimation, and Apple Watch ECG integration workflows.

---

## Features

- ECG heartbeat segmentation and preprocessing
- Patient-wise train/validation/test splitting
- Standard DS1/DS2 inter-patient split with no shared patients
- Beat timing (R-R interval) features
- 1D CNN and compact CNN architectures
- Dynamic INT8 quantization for model compression
- Robustness testing under noisy ECG conditions
- Real-time ECG AI dashboard using Streamlit
- Apple Watch ECG workflow integration
- Deployment-oriented latency and model size benchmarking

---

## Dataset

This project uses the MIT-BIH Arrhythmia Dataset:

- 48 ECG recordings
- 109,209 extracted heartbeat segments
- 5 AAMI arrhythmia classes
- 360 Hz sampling frequency

Dataset Link:
https://physionet.org/content/mitdb/1.0.0/

---

## Model Performance

### Standard inter-patient split (DS1/DS2)

Models train on 18 recordings, validate on 4 and are tested on 21 (47,337 beats), with no patient in more than one set. Record 202 is left out of the usual DS2 test set because it comes from the same person as record 201, which is in training. The four paced recordings and the unknown (Q) class are also left out.

| Model | Accuracy | Macro F1 | V recall | V precision | S recall | S precision |
|---|---|---|---|---|---|---|
| Small CNN | 89% | 0.47 | 72% | 81% | 8% | 8% |
| **Small CNN + beat timing** | **90%** | **0.56** | **89%** | **80%** | **46%** | **40%** |
| Full CNN | 78% | 0.40 | 85% | 49% | 10% | 3% |
| Full CNN + beat timing | 93% | 0.53 | 86% | 85% | 20% | 37% |

V = ventricular beats, S = supraventricular beats. About 89% of test beats are normal, so always predicting "normal" would also score 89% accuracy. Macro F1 and the per-class scores say more.

Beat timing adds three values per beat: the time since the previous beat, and the gaps before and after the beat relative to the average of the 10 earlier gaps. Supraventricular beats look almost normal but come early, so a model that sees only one beat at a time misses most of them.

Limitations:

- Fusion (F) beats are still mostly missed (11% recall for the Small CNN with timing).
- Each result is from one training run, so small differences may not be meaningful.
- Timing uses the dataset's expert-checked beat positions. A live device would have to detect beats itself, and would answer one beat late.

### Earlier results

The baseline splits heartbeats at random, so the same patients appear in training and test. The other models split patients at random. All of them used different test sets and earlier training settings, and include paced and unknown (Q) beats, so they can't be compared directly with the table above.

| Model | Accuracy | Macro F1 |
|---|---|---|
| Baseline CNN (Random Split) | ~99% | Artificially Inflated |
| Patient-wise CNN | 69% | 0.43 |
| Small CNN | 67% | 0.47 |
| Quantized Small CNN | ~67% | ~0.46 |

---

## Optimization Results

Measured on the earlier models, without beat timing.

- Model compression: 0.94 MB → 0.07 MB
- ~92% reduction in model size
- Sub-millisecond inference latency
- Patient-wise CNN accuracy stays within ~1 point of clean under added Gaussian noise (noise level up to 0.3)
- Small CNN is less robust: accuracy falls from 67% to 61% and macro F1 from 0.47 to 0.43 at noise level 0.3

---

## Dashboard

The Streamlit dashboard supports:

- ECG waveform visualization
- Live arrhythmia prediction
- Confidence distribution analysis
- Robustness testing with noise injection
- Apple Watch ECG workflow demonstration

---

## Installation

Clone the repository:

```bash
git clone https://github.com/Chakradhar-Punur/CardioEdge.git
cd CardioEdge
```

Create a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the Project

Run ECG preprocessing before training:

```bash
python preprocessing.py
```

Train the baseline ECG CNN model:

```bash
python train.py
```

(Optional) Train the random-split baseline, saved as `Results/ecg_model.pth`. The same patients appear in the training and test sets, so its accuracy is inflated (expect about 97%; the ~99% in the table came from an earlier run):

```bash
python train.py --split random
```

(Optional) Train the compact Small CNN model:

```bash
python train_smaller_ecg_cnn.py
```

Train and test on the standard DS1/DS2 split with beat timing. `beat_timing.py` saves the timing values to `timing.npy` and only needs to run once. Leave out `--timing` to train on the beat shape alone:

```bash
python beat_timing.py
python train.py --split standard --timing
python train_smaller_ecg_cnn.py --split standard --timing
```

(Optional) Run robustness testing:

```bash
python robustness.py
```

(Optional) Run dynamic INT8 quantization and optimization. This needs all three models above (patient-wise, random-split and Small CNN):

```bash
python optimize.py
```

Launch the Streamlit ECG AI dashboard:

```bash
streamlit run app.py
```

The dashboard will open locally in your browser at:

```text
http://localhost:8501
```

---

## Project Structure

```text
CardioEdge/
│
├── app.py                          # Streamlit ECG AI dashboard
├── train.py                        # Baseline and patient-wise CNN training
├── train_smaller_ecg_cnn.py        # Compact Small CNN training
├── preprocessing.py                # ECG preprocessing and heartbeat extraction
├── beat_timing.py                  # Time between beats for each heartbeat
├── optimize.py                     # Dynamic INT8 quantization and optimization
├── robustness.py                   # Noise robustness testing
├── benchmark.py                    # Latency and model benchmarking
├── main.py                         # Main execution script
├── watch_pdf_to_csv.py             # Apple Watch ECG PDF to CSV conversion
│
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/                         # CNN model definitions
├── utils/                          # Helper and utility functions
├── data/                           # Dataset storage
├── Results/                        # Saved models and evaluation outputs
│
```

---

## Technologies Used

- Python
- PyTorch
- Streamlit
- NumPy
- Matplotlib
- WFDB
- Scikit-learn

---

## Future Work

- Beat detection, so timing works on raw ECG and in the dashboard
- Real-time Apple Watch ECG streaming
- Swift/Xcode native deployment
- Quantization-aware training
- Transformer-based ECG models
- Improved robustness and false positive reduction

---

## Author

Chakradhar Punur  
Rutgers University – MS in Computer Science