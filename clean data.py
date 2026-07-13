import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression

df = pd.read_csv("cleaned_data.csv")

df.head()

y_reg = df["price"]
X = df.drop("price", axis=1)
y_clf = (y_reg > y_reg.median()).astype(int)

X = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train_reg, y_test_reg = train_test_split(
    X,
    y_reg,
    test_size=0.2,
    random_state=42
)

_, _, y_train_clf, y_test_clf = train_test_split(
    X,
    y_clf,
    test_size=0.2,
    random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

model = LinearRegression()

model.fit(X_train, y_train_reg)

pred = model.predict(X_test)

print("MSE :", mean_squared_error(y_test_reg, pred))

print("R2 :", r2_score(y_test_reg, pred))

coef = pd.DataFrame()

coef["Feature"] = X.columns

coef["Coefficient"] = model.coef_

print(coef)

print(coef.reindex(coef.Coefficient.abs().sort_values(ascending=False).index).head(3))

log = LogisticRegression(max_iter=1000)

log.fit(X_train2, y_train2)

