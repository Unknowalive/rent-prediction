# 🏠 House Rent Prediction

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: PEP8](https://img.shields.io/badge/code%20style-PEP8-blue.svg)](https://peps.python.org/pep-0008/)
[![CI](https://github.com/Unknowalive/rent-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/Unknowalive/rent-prediction/actions/workflows/ci.yml)

Production-ready machine learning pipeline for predicting residential rent across major Indian cities. This project transforms the [House Rent Prediction tutorial](https://amanxai.com/2022/08/15/house-rent-prediction-with-machine-learning/) into a modular, testable, and deployable system suitable for real-world use.

## ✨ Features

- **Modular architecture** — separate modules for preprocessing, feature engineering, training, evaluation, and inference
- **Multiple model comparison** — Ridge, Random Forest, and Gradient Boosting
- **Hyperparameter tuning** — `GridSearchCV` with 5-fold cross-validation
- **Model persistence** — trained artifacts saved with Joblib
- **Feature importance visualization** — automated report generation
- **Streamlit web app** — interactive rent prediction UI
- **Docker support** — containerized deployment
- **GitHub Actions CI** — automated linting, training, and tests
- **EDA notebook** — exploratory data analysis workflow

## 📁 Project Structure

```
rent-prediction/
├── .github/workflows/ci.yml    # GitHub Actions CI pipeline
├── app/
│   └── streamlit_app.py        # Streamlit web application
├── config/
│   └── config.yaml             # Central configuration
├── data/                       # Dataset directory
├── logs/                       # Application logs
├── models/                     # Saved model artifacts (Joblib)
├── notebooks/
│   └── eda.ipynb               # Exploratory data analysis
├── reports/                    # Metrics JSON and plots
├── scripts/
│   ├── download_dataset.py   # Download official Kaggle dataset mirror
│   ├── generate_sample_data.py # Synthetic dataset generator
│   └── train.py                # End-to-end training pipeline
├── src/rent_prediction/        # Core Python package
│   ├── config.py
│   ├── data/preprocessing.py
│   ├── features/engineering.py
│   ├── models/
│   │   ├── trainer.py
│   │   ├── evaluator.py
│   │   └── predictor.py
│   ├── utils/logger.py
│   └── visualization/plots.py
├── tests/                      # Unit tests
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── setup.py
└── README.md
```

## 🚀 Installation

### Prerequisites

- Python 3.12+
- pip

### Local Setup

```bash
# Clone the repository
git clone https://github.com/Unknowalive/rent-prediction.git
cd rent-prediction

# Create and activate virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
pip install -e .
```

### Download Official Dataset

Download the [Kaggle House Rent Dataset](https://www.kaggle.com/datasets/iamsouravbanerjee/house-rent-prediction-dataset) (4,746 listings):

```bash
python scripts/download_dataset.py
```

Alternatively, generate synthetic data for quick testing:

```bash
python scripts/generate_sample_data.py --rows 2000
```

Place a custom CSV at `data/House_Rent_Dataset.csv` if you have your own export.

## 🧠 Training

Run the full training pipeline:

```bash
python scripts/train.py
```

This will:

1. Load and preprocess data
2. Engineer features (BHK, size, floor level, city, furnishing, etc.)
3. Compare Ridge, Random Forest, and Gradient Boosting
4. Tune hyperparameters with GridSearchCV
5. Save the best model to `models/best_model.joblib`
6. Export metrics to `reports/model_metrics.json`
7. Generate comparison and feature importance plots

### Example Output (Kaggle dataset, 4,746 rows)

```
Best model: random_forest
Test RMSE: ₹42,116
Test MAE:  ₹13,146
R² Score:  0.701
```

## 🔮 Prediction

### Python API

```python
from rent_prediction.config import ConfigLoader
from rent_prediction.models.predictor import RentPredictor

config = ConfigLoader("config/config.yaml").load()
predictor = RentPredictor(config)

rent = predictor.predict({
    "bhk": 2,
    "size": 1000,
    "floor_level": 2,
    "area_type": "Super Area",
    "city": "Delhi",
    "furnishing_status": "Semi-Furnished",
    "tenant_preferred": "Family",
    "bathroom": 2,
})

print(f"Predicted Rent: ₹{rent:,.0f}")
```

### Streamlit Web App

```bash
streamlit run app/streamlit_app.py
```

Open `http://localhost:8501` in your browser.

![Model Comparison](reports/model_comparison.png)

![Feature Importance](reports/feature_importance.png)

## 🐳 Docker

Build and run with Docker:

```bash
docker compose up --build
```

The Streamlit app will be available at `[http://localhost:8501](https://rent-prediction-dgkdgzd64fc9dyr3gt6wbb.streamlit.app/)`.

## 🧪 Testing

```bash
pytest tests/ -v --cov=rent_prediction --cov-report=term-missing
```

## 📊 Model Comparison

| Model              | CV RMSE   | Test RMSE | Test MAE  | R²    |
|--------------------|-----------|-----------|-----------|-------|
| Ridge              | ₹59,000   | ₹59,536   | ₹25,310   | 0.403 |
| Random Forest      | ₹57,523   | ₹42,116   | ₹13,146   | 0.701 |
| Gradient Boosting  | ₹55,599   | ₹43,805   | ₹14,674   | 0.677 |

*Results from the official Kaggle dataset (4,746 listings).*

## 📈 Feature Importance

After training, view `reports/feature_importance.png` for the top predictive features. Typically **City**, **Size**, and **BHK** dominate rent predictions.

## 🔧 Configuration

All paths, mappings, and training parameters are defined in `config/config.yaml`:

- City pin-code mappings (as in the original tutorial)
- Area type, furnishing, and tenant encodings
- Train/test split ratio
- GridSearchCV parameter grids
- Cross-validation folds

## 🛣️ Future Improvements

- [ ] Add XGBoost/LightGBM model candidates
- [ ] Integrate MLflow experiment tracking
- [ ] Add REST API with FastAPI
- [ ] Implement locality-level target encoding for `Area Locality`
- [ ] Add data drift monitoring
- [ ] Deploy to cloud (AWS/GCP/Azure)
- [ ] Add SHAP explainability for individual predictions
- [ ] Support batch prediction via CSV upload

## 📄 License

This project is licensed under the [MIT License](LICENSE).

## 🙏 Acknowledgements

- Dataset inspiration from [Kaggle House Rent Prediction](https://www.kaggle.com/datasets/iamsouravbanerjee/house-rent-prediction-dataset)
- Tutorial reference: [House Rent Prediction with Machine Learning](https://amanxai.com/2022/08/15/house-rent-prediction-with-machine-learning/) by Aman Kharwal

## 👤 Author

**UJJWAL KUMAR** — [GitHub](https://github.com/Unknowalive)

Built as a production-grade ML engineering portfolio project.
