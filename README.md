# CP-DETECT AI — Cerebral Palsy Early Prediction System

A clinical decision-support web app for early detection of Cerebral Palsy in infants using pose estimation + ML classifiers.

---

## 🚀 Quick Start (Local)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train ML models (RF + QDA; LSTM via separate command)
python models/train_models.py

# 3. (Optional) Train LSTM model
python models/train_lstm.py

# 4. Run the app
python run.py
# Open http://localhost:5000
```

Login credentials:
- **Doctor:** `doctor@cpdetect.ai` / `doctor123`
- **Admin:** `admin@cpdetect.ai` / `admin123`

---

## 🧠 AI Models Used

| Model | Type | Accuracy | Notes |
|-------|------|----------|-------|
| **Random Forest** | Ensemble | ~97.4% | Primary classifier |
| **QDA** | Probabilistic | ~94.5% | Quadratic Discriminant Analysis |
| **LSTM** | Deep Learning | ~91.8% | Train separately via `train_lstm.py` |
| **YOLOv8 Pose** | Pose Estimation | 89.2% | Keypoint detection |
| **BlazePose** | Pose Estimation | 92.7% | MediaPipe-based |
| **AlphaPose** | Pose Estimation | 94.1% | Highest accuracy |

---

## 🏋️ Training the Models

### Step 1 — Prepare dataset
Make sure one of these files exists:
```
data/infant_pose_dataset.csv          ← included in repo
data/final_cp_dataset_large.csv       ← optional, larger dataset
```
Both CSVs require columns: `left_arm_angle`, `right_arm_angle`, `left_leg_angle`, `right_leg_angle`, `head_tilt`, `torso_angle`, and a label column (`label` or `cp_label`).

### Step 2 — Train Random Forest + QDA
```bash
python models/train_models.py
```
Outputs: `models/random_forest.pkl`, `models/qda.pkl`, `models/lda.pkl`, `models/scaler.pkl`, `models/model_meta.json`

### Step 3 — Train LSTM (optional but recommended)
```bash
python models/train_lstm.py
```
Outputs: `models/cp_lstm.h5`, `models/cp_lstm_best.h5`

### Common Training Errors & Fixes

| Error | Fix |
|-------|-----|
| `ModuleNotFoundError: tensorflow` | `pip install tensorflow` |
| `ModuleNotFoundError: joblib` | `pip install scikit-learn joblib` |
| `FileNotFoundError: final_cp_dataset_large.csv` | Use fallback `infant_pose_dataset.csv` — already present, no action needed |
| `LSTM input shape mismatch` | Check `data/prepare_sequences.py` — input must be `(samples, 1, features)` |
| `QDA: The covariance matrix is ill-defined` | Pass `reg_param=0.05` to QDA (already set in train_models.py) |
| `RuntimeError: CUDA out of memory` | Add `CUDA_VISIBLE_DEVICES=""` before command to force CPU |
| `model_meta.json not found` | Run `train_models.py` first — it generates this file |

---

## ☁️ Deployment

### Option A — Railway (Recommended, zero-config)
1. Push project to GitHub
2. Go to [railway.app](https://railway.app) → **New Project** → **Deploy from GitHub repo**
3. Set environment variable: `SECRET_KEY=your_secret_here`
4. Railway auto-detects `Procfile` and deploys using gunicorn
5. ✅ Live at your Railway URL

### Option B — Render
1. Push to GitHub
2. New Web Service → select repo
3. **Build command:** `pip install -r requirements.txt && python models/train_models.py`
4. **Start command:** `python run.py`
5. Set env var: `SECRET_KEY=your_secret`

### Option C — Local / VPS
```bash
pip install -r requirements.txt
python models/train_models.py
gunicorn app:app --bind 0.0.0.0:5000
```

### Option D — Docker
```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
RUN python models/train_models.py
CMD ["python", "run.py"]
```

---

## 📁 Project Structure

```
cp_final_v5/
├── app.py                  ← Flask routes
├── run.py                  ← Entry point
├── requirements.txt
├── Procfile                ← For Railway/Render
├── railway.toml
├── data/
│   ├── infant_pose_dataset.csv
│   └── prepare_sequences.py
├── models/
│   ├── train_models.py     ← Train RF + QDA
│   ├── train_lstm.py       ← Train LSTM
│   ├── lstm_model.py       ← LSTM architecture
│   ├── random_forest.pkl
│   ├── qda.pkl
│   ├── scaler.pkl
│   └── model_meta.json
├── inference/
│   └── predict_cp.py       ← RF + QDA + LSTM prediction
├── pose/
│   ├── pose_estimation.py  ← YOLOv8 / BlazePose / AlphaPose
│   └── pose_analysis.py
├── static/
│   ├── css/main.css
│   └── pose/               ← Generated pose images
└── templates/
    ├── _nav.html
    ├── model_analysis.html ← Shows RF/QDA/LSTM + pose images
    └── pose.html           ← Analysis results
```
