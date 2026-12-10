**Problem Statement**

Airbnb provides a marketplace where stakeholders can explore accommodation options based on location, price, property type, room type and other listing features. The accommodation market is different from place to place, depending on the property features, accommodation types, market conditions, and pricing patterns, therefore, without structured analysis, it is difficult for stakeholders to evaluate how property features relate to advertised prices across different markets.

This project focuses on building a supervised machine learning regression model (Airbnb Listing Price Prediction Model) to estimate the advertised nightly listing price of an Airbnb property based on its features (such as city/location, room type, property type, accommodation capacity, bedrooms, bathrooms, host indicators, and available review scores). The model supports market intelligence, it is not a guaranteed recommendation, as it uses a simulated professional accommodation-market analytics engagement using Airbnb listing and historical review records covering 10 major cities. It's designed to help market analysts and property evaluators to benchmark advertised listing prices and understand key price drivers so that, they can make right market decisions and optimise business revenue.

**Success Criteria**

* **Baseline Outperformance: The final model outperforms a simple baseline (e.g., predicting the city-level median price) on standard regression metrics such as MAE, RMSE, and $R^2$.
* **Proper Currency Handling: Multi-currency prices are handled properly either through separate city-specific models or documented, dated exchange-rate conversions without pooling raw prices across different currencies.
* **Leakage Prevention & Interpretability: Target leakage is prevented, preprocessing steps are fully documented, and model performance is supported by error analysis and feature importance.
* **Reproducibility & Packaging: The final solution includes a saved model, a working inference script with input validation, automated tests, and clear setup instructions.
  
**Data Limitations and Ethics

* **Currency Differences: Listings.csv does not include a dedicated currency column, so raw prices across the 10 cities cannot be directly combined or compared because they don't share the same currency.
* **Missing Values: Key fields—including district information, host response/acceptance indicators, bedrooms, and listing-level review scores—contain missing values that require documented investigation and treatment.
* **Duplicate Review IDs & Review Scope: Reviews.csv contains 160 duplicated review_id values and includes only dates and identifiers (no written review text or individual ratings). Sentiment analysis is not supported, and any engineered review-activity features must account for these duplicates.
* **Occupancy & Revenue: Advertised listing prices do not establish actual bookings, occupancy rates, or realized rental revenue.
* **Data Privacy & Ethics: Analysis and outputs will avoid exposing unnecessary host or reviewer identifying information, and all conclusions will remain strictly grounded in the supplied records.
