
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