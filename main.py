import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE

# STEP 1: Load datasets
train_df = pd.read_csv("fraudTrain.csv")
test_df = pd.read_csv("fraudTest.csv")

print("Data loaded successfully")

# STEP 2: Reduce size (for speed)
train_df = train_df.sample(30000, random_state=42)
test_df = test_df.sample(10000, random_state=42)

print("Data sampled")

# STEP 3: Drop unnecessary columns
drop_cols = ['Unnamed: 0', 'trans_date_trans_time', 'cc_num', 'first', 'last',
             'street', 'city', 'state', 'zip', 'dob', 'trans_num']

train_df = train_df.drop(columns=drop_cols, errors='ignore')
test_df = test_df.drop(columns=drop_cols, errors='ignore')

print("Columns dropped")

# STEP 4: Convert categorical → numeric
train_df = pd.get_dummies(train_df)
test_df = pd.get_dummies(test_df)

print("Converted to numeric")

# STEP 5: Align columns
train_df, test_df = train_df.align(test_df, join='left', axis=1, fill_value=0)

print("Columns aligned")

# STEP 6: Split features & target
X_train = train_df.drop('is_fraud', axis=1)
y_train = train_df['is_fraud']

X_test = test_df.drop('is_fraud', axis=1)
y_test = test_df['is_fraud']

print("Data split")

# STEP 7: Handle imbalance using SMOTE
smote = SMOTE(random_state=42)
X_train, y_train = smote.fit_resample(X_train, y_train)

print("After SMOTE:", pd.Series(y_train).value_counts())

# STEP 8: Scale data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Data scaled")

# STEP 9: Train improved Random Forest
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    class_weight='balanced',
    random_state=42
)

model.fit(X_train, y_train)

print("Model trained")

# STEP 10: Predict probabilities
y_prob = model.predict_proba(X_test)[:, 1]

# STEP 11: Adjust threshold (IMPORTANT)
threshold = 0.5
y_pred = (y_prob > threshold).astype(int)

print("Prediction done")

# STEP 12: Evaluate
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))