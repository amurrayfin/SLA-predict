
# Code used to predict whether a incident will breach it's SLA at
# the time of receiving its first update using an RF ML solution.

#=============================================================
#       MLFlow imports and setup
#=============================================================

#setting up MLFLow to ensure tracking

import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("SLA Prediction")


#=============================================================
#       Requirement Imports
#=============================================================

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split
# needed to split data for training and testing of the dataset
from sklearn.ensemble import RandomForestClassifier
#ML model used for modelling
from sklearn.preprocessing import OneHotEncoder
# Converts categorical information from the dataset such as "category = hardware"
# into numerical form for the model to use
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
# Allows checking of permutations to understand importance levels
# of features in the model

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score
)
# Metrics used to measure the performance of the model
# f1_score 

#=============================================================
#       Reading Dataset
#=============================================================

# Continuation of the dataset used for Intelligence Engineering CW1
# Dataset has undergone some preprocessing in another code file.

df = pd.read_csv(r"datasets\Clean Set .csv")

#=============================================================
#       Preparing Dataset for Modelling
#=============================================================

df["sys_created_at"] = pd.to_datetime(df["sys_created_at"], format="%d/%m/%Y %H:%M")
df["sys_updated_at"] = pd.to_datetime(df["sys_updated_at"], format="%d/%m/%Y %H:%M")
df["sys_mod_count"] = pd.to_numeric(df["sys_mod_count"])

# The same incident can have multiple entries, so the initial update of
# a given Incident Number must be selected for prediction

df_initial =( df.sort_values(["sys_updated_at", "sys_mod_count"])
             .drop_duplicates(subset = "number", keep = "first")
             .copy()
             )
# Sorts incidents by their amount of updates and the times they were updated at
# it then removes any duplicates of "number" which is the incident ID, keeping 
# only the first instance of it
# it then copies this modified dataset and saves it as df_initial

# To test the accurracy of the model, the final updated version of an incident
# is needed. These store whether or not an incident did actually breach its SLA.

df_final = ( df.sort_values(["sys_updated_at", "sys_mod_count"])
             .drop_duplicates(subset = "number", keep = "last")
             .copy()
             )
# works the same as above only keeping the last version of each 
# incident as sorted.

# Want to be sure that every incident is actually resolved or "Closed"
# so implement system to print out any incidents that are not closed
not_closed = df_final[df_final["incident_state"].astype(str).str.strip().str.lower() != "closed"]
print(not_closed["number"])
print(f"not_closed printed")

#=============================================================
#      Feature Prep
#=============================================================

# selecting features from the dataset for the model to use
features = ["category", "symptom", "impact", "urgency", "priority",
            "location", "contact_type", "subcategory"]


df_initial_drop_sla = df_initial.drop(columns = ["made_sla"])

df_initial_with_final_sla = df_initial_drop_sla.merge(
    df_final[["number", "made_sla"]],
    on = "number",
    how = "inner"
    )

# joining the made_sla from the final closed versions to the intial updated versions of the incident
# this allows for comparison with the made_sla values predicted by the model

df_model = df_initial_with_final_sla

X = df_model[features].copy()
y = df_model["made_sla"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


#=============================================================
#       One Hot Encoder
#=============================================================

# One Hot Encoder lets categorical data be converted into a form
# that Random Forest can model over

#define categorical features for the encoder to change

categorical_features = ["category", "subcategory", "symptom", 
                        "location", "contact_type"]

preprocessor = ColumnTransformer(transformers = [
("cat", OneHotEncoder(handle_unknown = "ignore"), categorical_features)
], remainder = "passthrough"
)
# One hot encoder selects and converts features listed in categorical_features
# leaving other features untouched

#=============================================================
#       Model
#=============================================================

model = Pipeline([("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators = 100,class_weight = "balanced",
        random_state = 17))   
    ])
# balanced weight selected as the dataset contains more made_sla = True
# which would push it towards better predicting the True and not the False case

#Implementing MLflow tracking points

with mlflow.start_run(run_name = "Random Forest Model"):

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    #param recording
    mlflow.log_param("model_type", "RandomForestClassifier")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("class_weight", "balanced")
    mlflow.log_param("random_state", 17)
    mlflow.log_param("feature_count", len(features))

    mlflow.log_metric("accuracy", accuracy_score(
        y_test, y_pred
    ))
    mlflow.log_metric("macro_f1", f1_score(
        y_test, y_pred , average = "macro"
    ))


    mlflow.log_metric("breach_recall", recall_score(
      y_test, y_pred, pos_label = False))


    mlflow.sklearn.log_model(model,
                             name = "random_forest_model",
                             serialization_format = "skops",
                             skops_trusted_types = ["sklearn.tree._tree.Tree"])

# trusted type necessary to prevent untrusted type error