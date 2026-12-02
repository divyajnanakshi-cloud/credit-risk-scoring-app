# Credit Score Prediction and Risk Classification

Predicts an applicant's credit score from their financial and demographic profile, puts them in a **Low / Medium / High** risk tier, and explains each prediction with **SHAP**. Training compares three regressors (Random Forest, Gradient Boosting, MLP) across repeated random splits and keeps the best one. A Flask web app takes a CSV or Excel file of applicants and shows, for each person, the predicted score, the risk tier and lending decision, a SHAP waterfall plot, and a short note naming the factor that pulls the score down most. High-risk applicants are pointed to a budget-tracking page with steps for improving their profile.

## Features

- **Model comparison:** RandomForestRegressor, GradientBoostingRegressor and MLPRegressor (64-32), each trained on 20 random 80/20 splits; the model with the highest held-out R² is saved.
- **Risk tiers:** score >= 750 is Low Risk (likely approval), 650-749 is Medium Risk (approval with caution), < 650 is High Risk (likely rejection).
- **Explainability:** a global SHAP importance plot, a beeswarm summary and a sample waterfall after training; a per-applicant waterfall plot in the app.
- **Personalised advice:** turns the most negative SHAP contribution into a plain-language reason, a suggested action and its approximate impact in score points.
- **Batch scoring web app:** upload a `.csv` or `.xlsx` file; unseen categories are handled safely.
- **Budget tracker:** improvement steps and a simple monthly budget calculator for high-risk users.

## Architecture

```mermaid
flowchart LR
    A[Training data<br/>.xlsx / .csv] --> B[features.py<br/>label encoding]
    B --> C[train.py<br/>StandardScaler + RF / GB / MLP<br/>x 20 random splits]
    C -->|best R2| D[(artifacts/<br/>model, scaler,<br/>encoders, SHAP background)]
    C --> E[explain.py<br/>global SHAP plots]
    U[Uploaded applicants] --> F[webapp/app.py]
    D --> F
    F --> G[features.encode_for_inference]
    G --> H[Predicted score]
    H --> I[risk.py<br/>Low / Medium / High]
    H --> J[SHAP waterfall]
    J --> K[advice.py<br/>personalised summary]
    I --> L[Results page]
    J --> L
    K --> L
```

## Tech stack

Python, pandas, NumPy, scikit-learn, SHAP, Matplotlib, Flask, pytest.

## Project structure

```
credit_default_prediction/
├── src/credit_risk/
│   ├── config.py        # feature schema, risk thresholds, artifact names
│   ├── features.py      # label encoding for training and inference
│   ├── train.py         # model comparison + saving the best model (CLI)
│   ├── registry.py      # save/load the model bundle
│   ├── risk.py          # score -> risk tier and decision
│   ├── explain.py       # SHAP explainer and plots
│   ├── advice.py        # SHAP values -> personalised advice text
│   ├── synthetic.py     # random demo data with the same schema
│   └── webapp/
│       ├── app.py       # Flask app factory and routes
│       ├── templates/   # homepage, creditscore, analysis, budget
│       └── static/      # style.css (SHAP plots are written to static/shap/)
├── tests/               # pytest: features, risk tiers, advice, end-to-end smoke test
├── examples/sample_applicants.csv   # synthetic applicants for trying the app
├── requirements.txt / requirements-dev.txt / pyproject.toml
├── .env.example
└── LICENSE
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"            # or: pip install -r requirements-dev.txt
cp .env.example .env               # then edit the values and export them
```

## Usage

**1. Train.** The training table needs the columns
`AGE, INCOME, EMPLOYMENT_STATUS, LOAN_AMOUNT, LOAN_TERM, INTEREST_RATE, NUM_OF_DEPENDENTS, MARITAL_STATUS, EDUCATION_LEVEL` and the target `CREDIT_SCORE`.

```bash
python -m credit_risk.train --data data/credit_score_training_data.xlsx \
    --artifacts artifacts --plots outputs/shap
```

No dataset? Generate random demo data with the same schema (the resulting model is meaningless and only shows the pipeline running):

```bash
python -m credit_risk.synthetic --rows 500 --out data/synthetic_credit.csv
python -m credit_risk.train --data data/synthetic_credit.csv
```

**2. Run the web app.**

```bash
export FLASK_SECRET_KEY=... DEMO_USERNAME=admin DEMO_PASSWORD=...
python -m credit_risk.webapp.app       # http://127.0.0.1:5000
```

Log in, open **Score applicants**, and upload `examples/sample_applicants.csv` or your own file.

**3. Use it from Python.**

```python
from credit_risk.risk import classify_risk
classify_risk(702.4)   # RiskAssessment(score=702.4, risk='Medium Risk', decision='Possible Approval with Caution')
```

## Results

The training dataset is not included in this repository, so no scores are reported here. To reproduce: run `train.py` on your data. It prints R², RMSE and MAE for every model and split, names the best model, prints ten actual vs predicted scores, and writes the SHAP plots to `outputs/shap/`.

## Tests

```bash
pytest -q
```

The tests cover feature encoding (including unseen categories), risk-tier boundaries, the advice text, and an end-to-end smoke test that trains on synthetic data, saves and reloads the bundle, and scores a file through the Flask app. They need no dataset or GPU and finish in under a minute on CPU.

## Limitations and future work

- **Optimistic selection:** the best model is picked by the highest R² over 20 random splits, which overstates expected performance. Cross-validation with a separate final test set would give a fairer estimate.
- **Encoding:** label encoding treats categories as ordered; one-hot or target encoding may suit the MLP better.
- **Fixed thresholds:** the 650/750 cut-offs are fixed rules, not learned from default outcomes.
- **Demo login only:** credentials come from environment variables and sign-ups are not stored. Real use needs proper authentication.
- **Possible next steps:** real-time financial data, adaptive recommendations, and stronger ensemble models.

## Acknowledgements

- [SHAP](https://github.com/shap/shap) by Lundberg and Lee, "A Unified Approach to Interpreting Model Predictions" (NeurIPS 2017).
- [scikit-learn](https://scikit-learn.org/) and [Flask](https://flask.palletsprojects.com/).

## License

MIT. See [LICENSE](LICENSE).
