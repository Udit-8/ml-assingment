# -*- coding: utf-8 -*-
"""
Created on Tue Aug 26 14:30:33 2025

@author: HP
"""

import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier

df = pd.read_csv("C:/Users/HP/Documents/Acads/Term4/ML - Supriya De/Datasets/nn.csv")
df.head()
df.shape

df1 = pd.get_dummies(df, ['rank'], drop_first=True, dtype=int)
df1.head()

x = df1.iloc[:,1:6]
y = df1.recruit

from sklearn.preprocessing import MinMaxScaler
mn = MinMaxScaler()
xp = mn.fit_transform(x)
xp = pd.DataFrame(xp)
xp.columns = x.columns
xp.describe()

mp = MLPClassifier(hidden_layer_sizes={3,}, activation="logistic")
mp.fit(xp, y)

mp.coefs_
mp.intercepts_

prpr = mp.predict_proba(xp)
new_df = xp
new_df['y'] = y
new_df['prob'] = prpr[:,1]
