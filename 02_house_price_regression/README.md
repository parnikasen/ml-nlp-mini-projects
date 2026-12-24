# 02 · House price regression

Predicts sale price from area, rooms, storeys, parking and amenities for 545 houses with ordinary least squares on standardised features.

**Findings**
- Test R² 0.65 and MAE 0.97 million, against MAE 1.75 million for a mean-price baseline; 5-fold CV R² ranges from 0.49 to 0.71.
- Bathrooms, area, air conditioning and storeys carry most of the signal; bedrooms add little once size is known.
- Errors grow with price; modelling log price lowers MAE in all five folds (CV mean 807k → 780k).

**Data:** `../data/Housing.csv`. **Runtime:** a few seconds.

Notebook: [house_price_regression.ipynb](house_price_regression.ipynb)
