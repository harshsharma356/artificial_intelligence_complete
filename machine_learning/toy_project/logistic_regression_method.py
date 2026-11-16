import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from mlxtend.plotting import plot_decision_regions
import pickle

df = pd.read_csv('/home/galdrux/artificial_intelligence/machine_learning/toy_project/placement.csv')

# print(df.head())
# print(df.info())


df = df.iloc[:,1:]

# print(df.head())
# print(df.info())



x = df.iloc[:,:2]
y=df.iloc[:,-1]

# print(x)
# print(y)

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.1)
scaler = StandardScaler()

x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)
# y_train = np.array(y_train)
# y_test = np.array(y_test)


print(x_train)
print(x_test)



clf = LogisticRegression()

clf.fit(x_train,y_train)


y_pred = clf.predict(x_test)

print(y_pred)
print(y_test)



print(accuracy_score(y_test,y_pred))

plot_decision_regions(x_train, y_train.values, clf=clf, legend=2)



pickle.dump(clf, open('model.pkl', 'wb'))