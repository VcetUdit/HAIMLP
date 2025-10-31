import pandas as pd
import hashlib

# Step 1: Data Collection
df = pd.DataFrame({
    'patient_id': [101, 102, 103, 104, 105],
    'age': [28, 34, None, 50, 45],
    'gender': ['F', 'M', 'F', 'M', 'F'],
    'fever': [1, 0, 1, 0, 1],
    'cough': [1, 1, 0, 1, 1],
    'fatigue': [0, 1, 1, 0, 1],
    'difficulty_breathing': [0, 1, 0, 1, None],
    'blood_pressure': ['120/80', '140/90', None, '130/85', '125/75'],
    'cholesterol': [180, 220, 210, None, 195]
})

# Step 2: Cleaning & Transformation
df = df.assign(
    age=df['age'].fillna(df['age'].mean()),
    cholesterol=df['cholesterol'].fillna(df['cholesterol'].mean()),
    difficulty_breathing=df['difficulty_breathing'].fillna(0)
)

bp_split = df['blood_pressure'].dropna().str.split('/', expand=True).astype(float)
df['systolic_bp'] = bp_split[0].reindex(df.index).fillna(bp_split[0].mean())
df['diastolic_bp'] = bp_split[1].reindex(df.index).fillna(bp_split[1].mean())
df.drop(columns='blood_pressure', inplace=True)

# Step 3: Data Integration
tests = pd.DataFrame({
    'patient_id': [101, 102, 103, 104, 105],
    'glucose': [95, 110, 120, 140, 130],
    'bmi': [22.5, 27.3, 24.8, 29.0, 26.1]
})
df = df.merge(tests, on='patient_id')

# Step 4: Anonymization & Finalization
df['anon_id'] = df['patient_id'].apply(lambda x: hashlib.sha256(str(x).encode()).hexdigest())
df['high_cholesterol'] = (df['cholesterol'] > 200).astype(int)
df = df[['anon_id', 'age', 'gender', 'fever', 'cough', 'fatigue', 'difficulty_breathing',
         'systolic_bp', 'diastolic_bp', 'cholesterol', 'high_cholesterol', 'glucose', 'bmi']]

# Step 5: Export
df.to_csv('clean_patient_profile_dataset.csv', index=False)
print("✅ Cleaned dataset saved as 'clean_patient_profile_dataset.csv'")
print(df)
