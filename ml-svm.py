from __future__ import print_function
import pandas as pd
import numpy as np
import sklearn as sk
from matplotlib import pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.utils import compute_sample_weight


import warnings


warnings.filterwarnings('ignore')

# download the dataset
url= "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-ML0101EN-SkillsNetwork/labs/Module%203/data/creditcard.csv"
raw_data = pd.read_csv(url)
print(raw_data.head(10))

label = raw_data.Class.unique()
sizes = raw_data.Class.value_counts().values
fig, ax = plt.subplots()
ax.pie(sizes, labels=label, autopct = '%1.3f%%' )
ax.set_title('Target Class Distribution')
plt.show()

plt.figure()
correlation_values = raw_data.corr()['Class'].drop('Class')
correlation_values.plot(kind = 'barh', title = 'Correlation with Target Class', figsize=(10,6))
plt.show()

#standadize the features by removing the mean and scaling to unit variance
raw_data.iloc[:, 1:30] = StandardScaler().fit_transform(raw_data.iloc[:, 1:30])
data_matrix = raw_data.values

X = data_matrix[:, 1:30]
y = data_matrix[:, 30]  
X= normalize(X, norm='l1')
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

#build a decision tree classifier
w_train = compute_sample_weight('balanced', y_train)

dt = DecisionTreeClassifier(max_depth = 4, random_state=35)
dt.fit(X_train, y_train, sample_weight= w_train)
plt.figure()
plot_tree(dt, filled=True)
plt.show()

svm = LinearSVC(class_weight='balanced', random_state=31, loss='hinge', fit_intercept=False)
svm.fit(X_train, y_train)

#evaluate the models
y_pred_dt = dt.predict_proba(X_test)[:,1]
roc_auc_dt = roc_auc_score(y_test, y_pred_dt)
print('Decision Tree ROC AUC: %.3f' % roc_auc_dt)

y_pred_svm = svm.decision_function(X_test)
roc_auc_svm = roc_auc_score(y_test, y_pred_svm)
print('SVM ROC AUC: %.3f' % roc_auc_svm)

#compare the models


