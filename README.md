# Spotify Hit Predictor

## Project Overview

This project is an end-to-end Machine Learning analysis that explores whether a Spotify track can be predicted as a **hit** based on its audio characteristics and genre.

The project uses the **Spotify Tracks Dataset**, containing more than 114,000 tracks and audio features collected through the Spotify Web API.

The original `popularity` score was transformed into a binary target:

- **Hit = 1** if `popularity > 70`
- **Not a Hit = 0** otherwise

This makes the task a **binary classification problem**.

## Dataset

The dataset contains information such as:

- track and artist information
- popularity
- duration
- explicit content
- danceability
- energy
- loudness
- speechiness
- acousticness
- instrumentalness
- liveness
- valence
- tempo
- time signature
- genre

The target variable is highly imbalanced, with only a small proportion of tracks classified as hits. Because of this, model evaluation focuses mainly on **Precision, Recall, and F1-score**, rather than accuracy alone.

Dataset source: Spotify Tracks Dataset on Kaggle  
https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset

## Project Workflow

The notebook follows a complete Machine Learning workflow:

1. Data loading and initial exploration
2. Exploratory Data Analysis (EDA)
3. Data cleaning
4. Target definition
5. Feature engineering
6. Genre encoding
7. Train / validation / test split
8. Feature scaling where required
9. Training multiple classification models
10. Handling class imbalance
11. Model comparison
12. Final evaluation on unseen test data
13. Threshold tuning
14. Feature importance and model explainability

## Data Cleaning

The dataset was inspected for:

- missing values
- duplicate records
- suspicious values and outliers
- incorrect or inconsistent data types

Track duration was also examined because very short or unusually long recordings may represent unusual observations such as mixes, podcasts, or other non-standard tracks.

## Feature Engineering

Several new features were created to capture additional relationships in the data.

Examples include:

- `duration_min`
- `log_duration`
- `loudness_normalized`
- `is_live`
- `is_instrumental`
- `explicit_X_speech`

Additional transformations, combinations, ratios, and interaction features were created from audio characteristics such as energy, danceability, acousticness, and valence.

For genre encoding, the most frequent genres were retained while less frequent genres were grouped into an **Other** category before one-hot encoding.

## Data Splitting

The data was divided into:

- **60% training**
- **20% validation**
- **20% testing**

Stratified sampling was used to preserve the proportion of hit and non-hit tracks across the subsets.

The test set was kept separate until the final evaluation.

## Models

Five classification algorithms were trained and compared:

- Logistic Regression
- K-Nearest Neighbours (KNN)
- Decision Tree
- Random Forest
- XGBoost

Class balancing techniques were used where appropriate because of the strong imbalance between hit and non-hit tracks.

## Model Comparison

Validation performance:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| XGBoost | 0.854 | 0.141 | 0.731 | **0.236** |
| Random Forest | 0.734 | 0.076 | 0.683 | 0.136 |
| Logistic Regression | 0.634 | 0.064 | 0.802 | 0.119 |
| Decision Tree | 0.455 | 0.049 | 0.908 | 0.093 |
| KNN | 0.964 | 0.132 | 0.033 | 0.053 |

Although KNN achieved high accuracy, its recall for hit songs was extremely low. This demonstrates why accuracy alone can be misleading for an imbalanced classification problem.

**XGBoost achieved the highest F1-score and provided the best overall balance between precision and recall.**

## Final Model

XGBoost was selected as the final model and evaluated on the held-out test set.

For the **Hit** class, the final evaluation produced approximately:

- Precision: **0.13**
- Recall: **0.70**
- F1-score: **0.23**

Overall test accuracy was approximately **0.85**.

The model successfully detected a substantial proportion of hit songs, although precision remained relatively low due to the strong class imbalance and the resulting number of false positives.

## Threshold Tuning

Because missing a real hit can represent a lost opportunity, recall is particularly important in this use case.

The classification threshold was lowered from the default value of `0.5` to `0.3`.

With the lower threshold, recall increased, meaning that more actual hits were detected. However, precision decreased because more non-hit tracks were also classified as hits.

This demonstrates the **precision-recall trade-off** and shows how the model can be adjusted depending on the business objective.

## Feature Importance

Feature importance analysis was performed to better understand the XGBoost model.

Some of the most influential features included:

- `is_live`
- `instrumentalness`
- `is_instrumental`
- genre-related features
- `explicit_X_speech`
- `acousticness`
- `energy`
- `tempo_sweet_spot`
- `duration_min`

Several engineered features appeared among the most important predictors, suggesting that feature engineering captured useful patterns beyond the original variables.

> **Note:** `Unnamed: 0` also appeared with high feature importance. This appears to be an index column rather than a meaningful musical feature and should be removed before training in a refined version of the model.

## Limitations

The dataset is highly imbalanced, which makes identifying hit songs challenging and leads to a trade-off between recall and precision.

Genre-related variables also contribute to the predictions. If certain genres or types of artists are underrepresented in the training data, the model may perform differently across groups.

Additionally, Spotify popularity depends on many factors that are not represented by audio features alone, such as marketing, artist popularity, social media exposure, playlist placement, release timing, and cultural trends.

Therefore, the model should be interpreted as a predictive experiment based on the available features rather than a complete explanation of what makes a song successful.

## Technologies Used

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost

## How to Run

1. Clone the repository.
2. Install the required Python libraries.
3. Add the dataset to the expected project location.
4. Open the Jupyter Notebook.
5. Run the cells from top to bottom.

Example:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost jupyter
```

Then start Jupyter:

```bash
jupyter notebook
```

## Repository Structure

```text
spotify-hit-predictor/
│
├── spotify_hit_predictor_challenge.ipynb
├── README.md
└── dataset/
    └── dataset.csv
```

The exact dataset filename/path should match the path used inside the notebook.

## Conclusion

This project demonstrates a complete Machine Learning classification workflow, from data exploration and cleaning to feature engineering, model training, evaluation, threshold tuning, and explainability.

Among the five tested algorithms, **XGBoost achieved the strongest validation F1-score** and was selected as the final model. The results also highlight the challenges of highly imbalanced datasets: high overall accuracy does not necessarily mean that a model can effectively identify the minority class.

The project shows how model selection, class balancing, feature engineering, and threshold selection can be combined to build a more useful classifier for Spotify hit prediction.
