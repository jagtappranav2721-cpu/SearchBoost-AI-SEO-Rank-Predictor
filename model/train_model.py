import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import LabelEncoder

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import joblib


# ---------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------

df = pd.read_csv(
    "data/seo_dataset.csv"
)

print("\nDATASET LOADED SUCCESSFULLY\n")

print(df.head())


# ---------------------------------------------------
# REMOVE TEXT COLUMNS
# ---------------------------------------------------

# Machine Learning models need numerical data

df = df.drop(
    columns=[
        "title",
        "meta_description"
    ]
)


# ---------------------------------------------------
# ENCODE TARGET LABELS
# ---------------------------------------------------

# Convert:
# High / Medium / Low
# into numerical values

encoder = LabelEncoder()

df["seo_rank"] = encoder.fit_transform(
    df["seo_rank"]
)

print("\nENCODED LABELS:\n")

print(df["seo_rank"].value_counts())


# ---------------------------------------------------
# SEPARATE FEATURES & TARGET
# ---------------------------------------------------

X = df.drop(
    "seo_rank",
    axis=1
)

y = df["seo_rank"]


# ---------------------------------------------------
# SPLIT DATASET
# ---------------------------------------------------

# 80% Training
# 20% Testing

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.2,

    random_state=42
)


print("\nDATA SPLIT COMPLETED")

print(f"Training Data: {len(X_train)}")

print(f"Testing Data: {len(X_test)}")


# ---------------------------------------------------
# CREATE RANDOM FOREST MODEL
# ---------------------------------------------------

model = RandomForestClassifier(

    n_estimators=100,

    random_state=42
)


# ---------------------------------------------------
# TRAIN MODEL
# ---------------------------------------------------

print("\nTRAINING MODEL...\n")

model.fit(
    X_train,
    y_train
)

print("MODEL TRAINING COMPLETED")


# ---------------------------------------------------
# MAKE PREDICTIONS
# ---------------------------------------------------

predictions = model.predict(
    X_test
)


# ---------------------------------------------------
# MODEL ACCURACY
# ---------------------------------------------------

accuracy = accuracy_score(
    y_test,
    predictions
)

print(f"\nMODEL ACCURACY: {accuracy:.2f}")


# ---------------------------------------------------
# CLASSIFICATION REPORT
# ---------------------------------------------------

print("\nCLASSIFICATION REPORT:\n")

print(

    classification_report(

        y_test,

        predictions
    )
)


# ---------------------------------------------------
# CONFUSION MATRIX
# ---------------------------------------------------

print("\nCONFUSION MATRIX:\n")

print(

    confusion_matrix(

        y_test,

        predictions
    )
)


# ---------------------------------------------------
# FEATURE IMPORTANCE
# ---------------------------------------------------

print("\nFEATURE IMPORTANCE:\n")

feature_importance = pd.DataFrame({

    "Feature": X.columns,

    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(

    by="Importance",

    ascending=False
)

print(feature_importance)


# ---------------------------------------------------
# SAVE TRAINED MODEL
# ---------------------------------------------------

joblib.dump(

    model,

    "model/seo_model.pkl"
)

print("\nMODEL SAVED SUCCESSFULLY")


# ---------------------------------------------------
# SAVE LABEL ENCODER
# ---------------------------------------------------

joblib.dump(

    encoder,

    "model/label_encoder.pkl"
)

print("LABEL ENCODER SAVED SUCCESSFULLY")


# ---------------------------------------------------
# FINAL SUCCESS MESSAGE
# ---------------------------------------------------

print("\nAI SEO MODEL READY FOR PREDICTIONS")