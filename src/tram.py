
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


print(
    df_final.loc[
        df_final["number"] == "INC0000261",
        ["number", "incident_state", "sys_updated_at", "sys_mod_count"]
    ]
)


print(
    not_closed.loc[
        not_closed["number"] == "INC0000261",
        ["number", "incident_state", "sys_updated_at", "sys_mod_count"]
    ]
)

print(len(df_final))
print(len(not_closed))