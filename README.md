# House Price Prediction | Machine Learning Regression

A machine-learning project that estimates residential property prices from property characteristics such as city, area, bedrooms, bathrooms, age, furnishing, parking, amenities, and metro connectivity.

> **Dataset note:** The included CSV is a synthetic educational dataset created for this project. It is not sourced from verified property transactions and must not be used for real-world financial or legal valuation decisions.

## Business problem

Real-estate agencies often need a consistent starting estimate for property prices. This project demonstrates how regression models can learn relationships between property features and historical example prices to generate an estimated price.

## Project objectives

- Explore and understand property data.
- Clean missing and duplicate records.
- Encode categorical features and scale numerical features.
- Compare multiple regression algorithms.
- Evaluate models using MAE, MSE, RMSE, and R².
- Save the selected model.
- Serve predictions through a Streamlit web app.

## Dataset

File: `data/house_price_prediction_dataset.csv`

- 1,200 synthetic property records
- 14 columns
- Target: `price_lakhs`

| Column | Description |
|---|---|
| `city` | Property city |
| `area_sqft` | Built-up area in square feet |
| `bedrooms` | Number of bedrooms |
| `bathrooms` | Number of bathrooms |
| `property_type` | Apartment, Independent House, or Villa |
| `age_years` | Property age |
| `floor` | Property floor |
| `total_floors` | Total floors in the building |
| `parking_spaces` | Number of parking spaces |
| `furnishing_status` | Unfurnished, Semi-furnished, or Furnished |
| `distance_to_city_center_km` | Distance to city center |
| `amenities_count` | Number of amenities |
| `near_metro` | Metro proximity indicator |
| `price_lakhs` | Target property price in lakh rupees |

The dataset intentionally contains a small number of missing values in selected columns so preprocessing can be demonstrated.

## Repository structure

```text
House_Price_Prediction/
├── data/
│   └── house_price_prediction_dataset.csv
├── models/
│   └── house_price_model.pkl       # generated after training
├── reports/
│   ├── model_comparison.csv        # generated after training
│   ├── best_model_metrics.json     # generated after training
│   └── test_predictions.csv        # generated after training
├── eda.py
├── train.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/House_Price_Prediction.git
cd House_Price_Prediction
```

### 2. Create and activate a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Explore the dataset

```bash
python eda.py
```

This prints dataset diagnostics and saves price distribution, boxplot, area-versus-price, and correlation charts in `reports/`.

## Train the models

```bash
python train.py
```

The training script:
1. Loads the CSV and removes duplicate rows.
2. Splits the data into training and testing sets.
3. Imputes missing numerical values with the median.
4. Imputes missing categorical values with the most frequent value.
5. Scales numerical features and one-hot encodes categorical features.
6. Trains and compares Linear Regression, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting, and Extra Trees.
7. Selects the leading model and tunes Random Forest if it is the top model.
8. Saves the model and evaluation reports.

All preprocessing is fitted using training data within a scikit-learn pipeline to help prevent data leakage.

## Run the web application

Train the model first, then run:

```bash
streamlit run app.py
```

Enter property details in the web interface and select **Predict house price**.

## Evaluation metrics

- **MAE:** Mean Absolute Error. Lower is better.
- **MSE:** Mean Squared Error. Lower is better.
- **RMSE:** Root Mean Squared Error, in the same unit as the target. Lower is better.
- **R²:** Proportion of target variance explained by the model. Higher is generally better.

After training, see `reports/model_comparison.csv` and `reports/best_model_metrics.json` for measured results. Do not claim a performance score until the script has been run.

## Future improvements

- Replace synthetic examples with verified, recent property transaction data.
- Add neighborhood, property condition, land area, and construction quality features.
- Perform geographic and time-based validation where suitable data is available.
- Add model explainability with permutation importance or SHAP.
- Track model performance and retrain when market conditions change.
- Deploy the application using Streamlit Community Cloud or another hosting service.

## Limitations

This is an educational demonstration. Real property prices depend on locality, transaction date, legal status, construction quality, market demand, and many other factors not represented in this dataset. The synthetic target values are generated from simulated relationships and do not establish actual market accuracy.

## Author

Add your name, LinkedIn, and portfolio links here.
