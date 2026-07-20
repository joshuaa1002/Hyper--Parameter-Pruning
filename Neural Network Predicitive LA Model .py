
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.tree import plot_tree, DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# Load data set using a dataframes
dataset_dict = {
    'Income': ['low', 'low', 'low', 'low', 'low', 'middle', 'middle', 'middle', 'middle', 'middle', 'high', 'high', 'high', 'high', 'high'],
    'Job_Status': ['False', 'False', 'True', 'True', 'False','False', 'False','True', 'False', 'False', 'False', 'False', 'True', 'True', 'False'],
    'Owns_House': ['False', 'False', 'False','True', 'False', 'False','False', 'True', 'True', 'True', 'True', 'True','False', 'False', 'False'],
    'Credit_Rating': ['fair','good','good', 'fair','fair', 'fair', 'good', 'good', 'excellent', 'excellent','excellent', 'good', 'good', 'excellent','fair'],
    'Class': ['No', 'No', 'Yes', 'Yes', 'No', 'No', 'No', 'No', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'No', 'No']
}
df = pd.DataFrame(dataset_dict)

# Prepare data
df = pd.get_dummies(df, columns=['Income', 'Credit_Rating'],  prefix='', prefix_sep='', dtype=int) #string literal conversions
df['Job_Status'] = (df['Job_Status'] == 'True').astype(int) # convert string 'True'/'False' to boolean then to int
df['Owns_House'] = (df['Owns_House'] == 'True').astype(int) # convert string 'True'/'False' to boolean then to int
df['Class'] = (df['Class'] == 'Yes').astype(int)

# Split the data
X, y = df.drop(columns='Class'), df['Class']
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.5, shuffle=False)

# Train model utilizing "gini" to determine which feautures to split on iteratively
dt_clf = DecisionTreeClassifier(
    max_depth=None,           # Maximum depth of the tree
    min_samples_split=2,      # Minimum number of samples required to split an internal node
    min_samples_leaf=1,       # Minimum number of samples required to be at a leaf node
    criterion='gini'          # Function to measure the quality of a split
)
dt_clf.fit(X_train, y_train)

# Make predictions
y_pred = dt_clf.predict(X_test)

# Evaluate model
print(f"Accuracy: {accuracy_score(y_test, y_pred)}")



# Visualize tree
plt.figure(figsize=(40, 25))
plot_tree(dt_clf, filled=True, feature_names=X.columns,
          class_names=['Not Approved', 'Approved'], impurity=False)
plt.show()

#Using procedual logic we can create an identical process using the same rules, and data as in our tree;producing the same results.
def loan_application_results(Job_Status, Owns_House, Income_high, Income_low, Credit_Rating_excellent, Credit_Rating_fair, Credit_Rating_good):
    
    # Procedural Logic 
    if Owns_House <= 0.5: # Owns_House == False
        if Job_Status <= 0.5: # Job_Status == False
            if Credit_Rating_fair <= 0.5: # Credit_Rating != Fair (must be Good or Excellent in this data slice)
                return 'Approved' 
            else:
                return 'Not Approved'
        else: # Job_Status == True
            return 'Approved'
    else: # Owns_House == True
        return 'Approved'


# 'Job_Status', 'Owns_House', 'high', 'low', 'excellent', 'fair', 'good'
# Translation: Job_Status=0, Owns_House=1, Income is not high/low (so middle), Credit_Rating=good
results = loan_application_results(
    Job_Status=0, 
    Owns_House=1, 
    Income_high=0, 
    Income_low=0, 
    Credit_Rating_excellent=0, 
    Credit_Rating_fair=0, 
    Credit_Rating_good=1
)

print(f"Result for the sample data: {results}")