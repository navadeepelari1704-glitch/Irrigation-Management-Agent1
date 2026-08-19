# Irrigation Management Agent

A Streamlit irrigation management agent for predicting water requirements, generating schedules, and recording actual usage.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The app works immediately with an ET-style fallback estimator. To use a trained model, place a pickled estimator at `models/water_requirement_model.pkl`. Its `predict()` method should accept a pandas DataFrame with these columns:

- `temperature`
- `humidity`
- `rainfall`
- `soil_moisture`
- `crop_coefficient`
- `area`

Usage records are saved to `data/water_usage.csv` and can be exported from the Usage log view.

## Publish with Streamlit Community Cloud

1. Push this folder to a GitHub repository.
2. Open [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Select the repository, branch, and `app.py` as the main file.
4. Click **Deploy**.
