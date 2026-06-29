# Housing-Crisis
# Athens Housing Crisis: Data Analytics & Machine Learning Project

This repository contains an end-to-end data science, machine learning, and econometrics pipeline designed to map, model, and forecast the housing affordability crisis in Athens, Greece, driven by tourist development and short-term rentals (Airbnb). 

By combining primary data collection via web scraping with advanced ensemble machine learning and micro-level econometric modeling, this project uncovers the spatial dynamics of urban rent pressure and the geographic spillover effects shifting the crisis from the city center to traditional working-class neighborhoods.

---

## Key Features & Methodology

* **Data Sourcing & Advanced Refining:**
  * **Primary Data:** Cleaned apartment rental listings extracted directly from Spitogatos via a custom automated web scraper.
  * **Secondary Data:** Localized short-term rental activity datasets sourced from Inside Airbnb (insideairbnb.com/get-the-data/).
  * **Data Engineering (refining.py):** Normalizes 164 unstructured, messy neighborhood string variations into 10 distinct master metropolitan regions, handles missing values via local medians, and removes rent outliers using the Interquartile Range (IQR) method.
* **Predictive Modeling (Stacking Ensemble):** Trains a multi-stage Stacking Classifier combining Random Forest, XGBoost, KNN, LDA, and SVM underneath a Logistic Regression meta-learner, achieving a 73.17% overall accuracy in classifying high-risk crisis zones.
* **Econometric Validation (OLS Regression):** Formulates a micro-level Ordinary Least Squares (OLS) model proving a statistically significant negative impact (p = 0.003) of short-term rental density on the defined Housing Affordability Index.
* **Scenario-Based Forecasting Simulation:** Uses a Random Forest Regressor to simulate an aggressive 18-month future outlook (+20% Airbnb expansion), successfully mapping a +4.53% geographic risk spillover effect targeting peripheral areas like Kallithea.

---

## Data Availability Note

Important: All raw and processed source datasets (including the final structured .csv files required to execute the pipeline) are bundled inside the repository's .zip archive. Please extract the archive to your root directory before running the scripts to populate the local data paths.
---


## Theoretical & Technical Inspiration
This analytical framework was heavily inspired by the structural and spatial insights of:
Lauster, N., and von Bergmann, J. (2024). "Housing Shortages and Doubled Up Households." Plan Canada, vol. 64 no. 4: 16-21.
Verma, D. (Kat Ireland Project). "Ireland Housing Crisis Data Analytics Project."

## Repository Structure

```text
├── data/                               # Extracted from the zip archive
│   ├── raw_spitogatos.csv              # Primary scraped data
│   ├── inside_airbnb_listings.csv      # Secondary source data
│   └── final_cleaned_housing_data.csv  # Merged & processed dataset
├── refining.py                         # Regex-based data cleaning & merging pipeline
├── modeling.py                         # Stacking ML models, OLS regression & forecasting
├── plots/                              # Generated visual insights
│   ├── inverse_rent_airbnb_relationship.png   (Log-scale OLS visualization)
│   └── future_price_forecasting.png          (18-month risk stratification bar chart)
└── README.md                           # Project overview and instructions
