# MedNLP: drug review classifier

MedNLP reads a patient's description of their symptoms or treatment, predicts which of three conditions it is about, and lists drugs that reviewers of that condition rated highly.

It covers **depression, high blood pressure and type 2 diabetes** only. Any other text is still forced into one of those three. This is a student research project, not medical advice.

## Results

Four classic models were trained on TF-IDF features from 13,944 Drugs.com reviews and tested on 4,686.

About 60% of the test reviews also appear word for word in the training set, because the dataset repeats reviews. The right-hand columns count only the 1,886 test reviews the models had not seen, and are the fairer measure.

| Model | Accuracy, full test set | Macro F1, full test set | Accuracy, unseen reviews | Macro F1, unseen reviews |
| --- | --- | --- | --- | --- |
| Linear SVM | 97.8% | 0.969 | **94.9%** | **0.934** |
| Logistic regression | 96.9% | 0.956 | 94.6% | 0.929 |
| Random forest | 95.9% | 0.945 | 89.9% | 0.875 |
| Decision tree | 94.8% | 0.927 | 87.2% | 0.840 |

The tree models drop most on unseen reviews, which suggests they had memorised repeated text. The app uses logistic regression by default.

## How it works

1. The app checks that the text is long enough and looks clinical.
2. The text is cleaned and turned into TF-IDF features.
3. The model predicts a condition and shows a probability for each of the three.
4. Drugs reviewed for that condition are ranked by how well their reviews match the text, then by rating and helpful votes.

The ranking reflects reviewers' opinions, not medical evidence, and a drug needs only three reviews to appear.

## Run it locally

You need Python. The built interface is included, so Node.js is needed only if you change the frontend.

```powershell
pip install -r requirements.txt
pip install scikit-learn==1.8.0
Copy-Item -Recurse ML_Model\saved models\saved
python run_local.py
```

Open http://127.0.0.1:8090.

- scikit-learn 1.8.0 is the version the models were saved with. The random forest and decision tree don't load in 1.10.0.
- The copy step is needed because the app looks for models in `models/saved/`, while the repository keeps them in `ML_Model/saved/`.
- For drug suggestions, put the Drugs.com review dataset's `drugsComTrain_raw.csv` in `data/`. Without it, the app predicts a condition but suggests no drugs.

To retrain the four models:

```powershell
python ML_Model/ml_benchmark.py --train data/drugsComTrain_raw.csv --test data/drugsComTest_raw.csv
```

To rebuild the interface: `npm install`, then `npm run build`.

## API

`POST /api/predict`

```json
{
  "review_text": "I have dizziness and high blood pressure for 3 days",
  "model_key": "tfidf_lr"
}
```

It returns the predicted condition, its probability, all three class probabilities and the drug list. `GET /api/models` shows which models are available, and `GET /api/ml/benchmark` returns the saved full-test-set scores.

## Project layout

| Folder | Contents |
| --- | --- |
| `backend/` | FastAPI app |
| `frontend/`, `public/` | React source and the built interface |
| `ML_Model/` | Training script, saved models and charts |
| `models/` | Code for the logistic regression, BiLSTM and BERT models |
| `utils/`, `explainability/`, `notebooks/` | Text cleaning, SHAP analysis and data exploration |

## Known limits

- The BiLSTM, BERT, BioBERT and ClinicalBERT options have code but no trained models in this repository, so the app lists them as unavailable. The accuracy figures on the app's model cards are typed in by hand, not taken from the results above.
- Reviews repeated across the training and test sets should be removed before retraining.

## Contributors

Dhyeykumar Patel, Balaji Mali, Prachi Jagdale
