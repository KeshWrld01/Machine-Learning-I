import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from google.colab import files

uploaded = files.upload()
filename = list(uploaded.keys())[0]

Titanic = pd.read_csv(filename, sep="\t")

Titanic.head()
Titanic.columns
Titanic.shape
Titanic.isnull().sum()

plt.figure(figsize=(10, 6))
sns.heatmap(Titanic.isnull(), cmap="spring")
plt.show()

Titanic.drop("Cabin", axis=1, inplace=True)
Titanic.head()

Titanic.dropna(inplace=True)
Titanic.isnull().sum()

plt.figure(figsize=(10, 6))
sns.heatmap(Titanic.isnull(), cbar=False)
plt.show()

pd.get_dummies(Titanic["Sex"]).head()
sex = pd.get_dummies(Titanic["Sex"], drop_first=True)
sex.head(4)

pd.get_dummies(Titanic["Embarked"]).head(4)
embarked = pd.get_dummies(Titanic["Embarked"], drop_first=True)
embarked.head(4)

pclass = pd.get_dummies(Titanic["Pclass"], drop_first=True)
pclass.head(4)

Titanic = pd.concat([Titanic, sex, embarked, pclass], axis=1)
Titanic.head()
