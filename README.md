# MedNLP + ML Drug Review Intelligence

End-to-end clinical text workflow with:

- NLP condition prediction from patient/review text
- Drug recommendation ranking for predicted condition
- ML benchmark insights (Logistic Regression, Decision Tree, Random Forest, SVM)
- Popup analysis desk (split view: Drug Intelligence + ML Benchmark Board)

## Current User Flow

1. User enters symptom/review text.
2. User selects NLP model from dropdown.
3. App predicts condition and confidence.
4. App recommends top drugs for predicted condition.
5. Analysis popup opens with blurred background:
   - Left side: drug recommendation focus
   - Right side: ML benchmark comparison, charts, ranking table, insights

## Tech Stack

- Frontend: React + Framer Motion + Tailwind (compiled to `public/assets`)
- Backend: FastAPI (`backend/index.py`)
- ML/NLP: scikit-learn, PyTorch/Transformers (for advanced models), pandas

## Project Structure

- `frontend/` - React source
- `backend/` - FastAPI API and inference/recommendation logic
- `ML_Model/` - 4-model ML benchmark scripts
- `models/` - NLP model code + saved artifacts
- `models/saved/ml_results/` - canonical benchmark outputs used by API/UI
- `public/assets/` - built JS/CSS + benchmark JSON fallback for UI
- `data/` - train/test CSV datasets

## Local Setup

1. Install Python dependencies:

```powershell
pip install -r requirements.txt
```

2. Install frontend dependencies:

```powershell
npm install
```

3. Build frontend assets:

```powershell
npm run build
```

4. Run backend:

```powershell
python run_local.py --reload
```

5. Open app:

- `http://127.0.0.1:8090/`
- `http://127.0.0.1:8090/health`

## ML Benchmark Training (4 Models)

Run on real dataset:

```powershell
python ML_Model/ml_benchmark.py --train data/drugsComTrain_raw.csv --test data/drugsComTest_raw.csv
```

Generated outputs:

- `models/saved/ml_results/ml_benchmark_results.json`
- `models/saved/ml_results/model_comparison.png`
- `models/saved/ml_results/training_time.png`
- `models/saved/ml_results/metrics_heatmap.png`
- confusion matrices for each model

The UI can also read fallback benchmark data from:

- `public/assets/ml_benchmark_results.json`

## API Endpoints

### Health

- `GET /health`
- `GET /api/health`

### Model metadata

- `GET /models`
- `GET /api/models`

### Prediction

- `POST /predict`
- `POST /api/predict`

Request body:

```json
{
  "review_text": "I have dizziness and high blood pressure for 3 days",
  "model_key": "tfidf_lr"
}
```

Response includes:

- `prediction`
- `confidence`
- `model`
- `model_key`
- `class_probabilities`
- `recommendations`
- `cleaned_text`
- `analysis_note`
- `input_quality`
- `inference_ms`

### ML benchmark results

- `GET /api/ml/benchmark`

Returns normalized benchmark rows for UI analytics.

## Notes

- This project is for educational/research purposes and not medical advice.
- Advanced NLP models may show unavailable status if artifacts or runtime deps are missing.
- Baseline TF-IDF + Logistic Regression is the default lightweight inference path.

## Key Contributors

- Dhyeykumar Patel
- Balaji Mali
- Prachi Jagdale
