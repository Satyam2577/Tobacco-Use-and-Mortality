# Tobacco Use and Mortality Machine Learning Project
# Complete End-to-End Implementation

"""
Project: Tobacco Use and Mortality Prediction (2004-2015)
Objective: Predict mortality likelihood based on tobacco use patterns
Dataset: Health survey data from England
"""

# ============================================================================
# 1. IMPORT LIBRARIES
# ============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, confusion_matrix, 
                             classification_report, roc_curve)
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

print("All libraries imported successfully!")

# ============================================================================
# 2. DATA LOADING
# ============================================================================

# Option 1: Load your actual dataset
# df = pd.read_csv('tobacco_mortality.csv')

# Option 2: Create synthetic dataset for demonstration
np.random.seed(42)

def create_synthetic_dataset(n_samples=5000):
    """Create a realistic synthetic tobacco mortality dataset"""
    
    data = {
        'age': np.random.randint(35, 85, n_samples),
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'smoking_status': np.random.choice(['Current', 'Former', 'Never'], n_samples, p=[0.3, 0.4, 0.3]),
        'cigarettes_per_day': np.random.randint(0, 40, n_samples),
        'years_smoking': np.random.randint(0, 50, n_samples),
        'age_started_smoking': np.random.randint(12, 30, n_samples),
        'income_level': np.random.choice(['Low', 'Medium', 'High'], n_samples),
        'education_level': np.random.choice(['High School', 'Bachelor', 'Graduate'], n_samples),
        'bmi': np.random.normal(27, 5, n_samples),
        'alcohol_consumption': np.random.choice(['None', 'Moderate', 'Heavy'], n_samples),
        'exercise_frequency': np.random.choice(['None', 'Weekly', 'Daily'], n_samples),
        'has_diabetes': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
        'has_hypertension': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
        'has_heart_disease': np.random.choice([0, 1], n_samples, p=[0.85, 0.15]),
    }
    
    df = pd.DataFrame(data)
    
    # Create mortality target based on risk factors
    mortality_risk = (
        (df['age'] - 35) * 0.01 +
        (df['smoking_status'] == 'Current').astype(int) * 0.3 +
        (df['cigarettes_per_day'] / 40) * 0.2 +
        (df['years_smoking'] / 50) * 0.15 +
        df['has_diabetes'] * 0.15 +
        df['has_hypertension'] * 0.1 +
        df['has_heart_disease'] * 0.2 +
        np.random.normal(0, 0.1, n_samples)
    )
    
    df['mortality'] = (mortality_risk > 0.5).astype(int)
    
    return df

# Create dataset
df = create_synthetic_dataset()
print(f"Dataset created with {len(df)} samples")
print(f"\nDataset shape: {df.shape}")

# ============================================================================
# 3. DATA EXPLORATION
# ============================================================================

print("\n" + "="*80)
print("DATA EXPLORATION")
print("="*80)

# Basic information
print("\nDataset Info:")
print(df.info())

print("\nFirst few rows:")
print(df.head())

print("\nBasic Statistics:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nTarget Variable Distribution:")
print(df['mortality'].value_counts())
print(f"\nMortality Rate: {df['mortality'].mean():.2%}")

# ============================================================================
# 4. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================

print("\n" + "="*80)
print("EXPLORATORY DATA ANALYSIS")
print("="*80)

# Mortality distribution
plt.figure(figsize=(14, 10))

plt.subplot(2, 3, 1)
df['mortality'].value_counts().plot(kind='bar', color=['green', 'red'])
plt.title('Mortality Distribution')
plt.xlabel('Mortality (0=No, 1=Yes)')
plt.ylabel('Count')

# Age distribution by mortality
plt.subplot(2, 3, 2)
df.boxplot(column='age', by='mortality', ax=plt.gca())
plt.title('Age Distribution by Mortality')
plt.suptitle('')

# Smoking status vs mortality
plt.subplot(2, 3, 3)
pd.crosstab(df['smoking_status'], df['mortality'], normalize='index').plot(kind='bar')
plt.title('Mortality Rate by Smoking Status')
plt.xlabel('Smoking Status')
plt.ylabel('Proportion')
plt.legend(['Survived', 'Mortality'])
plt.xticks(rotation=45)

# Cigarettes per day distribution
plt.subplot(2, 3, 4)
df[df['mortality']==1]['cigarettes_per_day'].hist(alpha=0.5, label='Mortality', bins=20, color='red')
df[df['mortality']==0]['cigarettes_per_day'].hist(alpha=0.5, label='No Mortality', bins=20, color='green')
plt.title('Cigarettes per Day Distribution')
plt.xlabel('Cigarettes per Day')
plt.ylabel('Frequency')
plt.legend()

# BMI vs Age colored by mortality
plt.subplot(2, 3, 5)
scatter = plt.scatter(df['age'], df['bmi'], c=df['mortality'], cmap='RdYlGn_r', alpha=0.5)
plt.colorbar(scatter, label='Mortality')
plt.title('Age vs BMI by Mortality')
plt.xlabel('Age')
plt.ylabel('BMI')

# Gender distribution
plt.subplot(2, 3, 6)
pd.crosstab(df['gender'], df['mortality'], normalize='index').plot(kind='bar')
plt.title('Mortality Rate by Gender')
plt.xlabel('Gender')
plt.ylabel('Proportion')
plt.legend(['Survived', 'Mortality'])

plt.tight_layout()
plt.savefig('eda_visualizations.png', dpi=300, bbox_inches='tight')
print("\nVisualization saved as 'eda_visualizations.png'")

# Correlation matrix for numerical features
print("\nCalculating correlation matrix...")
numerical_cols = df.select_dtypes(include=[np.number]).columns
corr_matrix = df[numerical_cols].corr()

plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Correlation Matrix - Numerical Features')
plt.tight_layout()
plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
print("Correlation matrix saved as 'correlation_matrix.png'")

# ============================================================================
# 5. DATA PREPROCESSING
# ============================================================================

print("\n" + "="*80)
print("DATA PREPROCESSING")
print("="*80)

# Create a copy for processing
df_processed = df.copy()

# Feature Engineering
print("\nFeature Engineering...")

# Calculate tobacco use duration
df_processed['tobacco_use_duration'] = np.maximum(df_processed['years_smoking'], 0)

# Create pack-years (standard measure in tobacco research)
df_processed['pack_years'] = (df_processed['cigarettes_per_day'] / 20) * df_processed['years_smoking']

# Age groups
df_processed['age_group'] = pd.cut(df_processed['age'], bins=[0, 45, 55, 65, 100], 
                                     labels=['35-45', '46-55', '56-65', '65+'])

# BMI categories
df_processed['bmi_category'] = pd.cut(df_processed['bmi'], 
                                       bins=[0, 18.5, 25, 30, 100],
                                       labels=['Underweight', 'Normal', 'Overweight', 'Obese'])

# Risk score (composite)
df_processed['health_risk_score'] = (
    df_processed['has_diabetes'] + 
    df_processed['has_hypertension'] + 
    df_processed['has_heart_disease']
)

print("New features created:")
print("- tobacco_use_duration")
print("- pack_years")
print("- age_group")
print("- bmi_category")
print("- health_risk_score")

# Encode categorical variables
print("\nEncoding categorical variables...")
categorical_cols = ['gender', 'smoking_status', 'income_level', 'education_level', 
                   'alcohol_consumption', 'exercise_frequency', 'age_group', 'bmi_category']

# One-hot encoding
df_encoded = pd.get_dummies(df_processed, columns=categorical_cols, drop_first=True)

print(f"Dataset shape after encoding: {df_encoded.shape}")

# Separate features and target
X = df_encoded.drop(['mortality', 'age_started_smoking'], axis=1)
y = df_encoded['mortality']

print(f"\nFeatures shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"\nFeature names: {list(X.columns)}")

# ============================================================================
# 6. TRAIN-TEST SPLIT
# ============================================================================

print("\n" + "="*80)
print("TRAIN-TEST SPLIT")
print("="*80)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set size: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
print(f"Test set size: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")
print(f"\nTraining set mortality rate: {y_train.mean():.2%}")
print(f"Test set mortality rate: {y_test.mean():.2%}")

# Feature Scaling
print("\nScaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Feature scaling completed!")

# ============================================================================
# 7. MODEL TRAINING
# ============================================================================

print("\n" + "="*80)
print("MODEL TRAINING")
print("="*80)

# Initialize models
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'SVM': SVC(probability=True, random_state=42)
}

# Train and evaluate each model
results = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    
    # Train model
    model.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None
    
    results[name] = {
        'model': model,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'predictions': y_pred,
        'probabilities': y_pred_proba
    }
    
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall: {recall:.4f}")
    print(f"  F1 Score: {f1:.4f}")
    if roc_auc:
        print(f"  ROC-AUC: {roc_auc:.4f}")

# ============================================================================
# 8. MODEL COMPARISON
# ============================================================================

print("\n" + "="*80)
print("MODEL COMPARISON")
print("="*80)

# Create comparison dataframe
comparison_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Accuracy': [results[m]['accuracy'] for m in results],
    'Precision': [results[m]['precision'] for m in results],
    'Recall': [results[m]['recall'] for m in results],
    'F1 Score': [results[m]['f1'] for m in results],
    'ROC-AUC': [results[m]['roc_auc'] for m in results]
})

print("\n", comparison_df.to_string(index=False))

# Visualize model comparison
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
for idx, metric in enumerate(metrics):
    ax = axes[idx//2, idx%2]
    comparison_df.plot(x='Model', y=metric, kind='bar', ax=ax, color='steelblue', legend=False)
    ax.set_title(f'{metric} Comparison', fontsize=14, fontweight='bold')
    ax.set_xlabel('')
    ax.set_ylabel(metric)
    ax.set_ylim([0, 1])
    ax.tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', padding=3)

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
print("\nModel comparison chart saved as 'model_comparison.png'")

# Find best model
best_model_name = comparison_df.loc[comparison_df['F1 Score'].idxmax(), 'Model']
best_model = results[best_model_name]['model']
print(f"\n🏆 Best Model: {best_model_name}")

# ============================================================================
# 9. DETAILED EVALUATION OF BEST MODEL
# ============================================================================

print("\n" + "="*80)
print(f"DETAILED EVALUATION: {best_model_name}")
print("="*80)

best_y_pred = results[best_model_name]['predictions']
best_y_proba = results[best_model_name]['probabilities']

# Confusion Matrix
cm = confusion_matrix(y_test, best_y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['No Mortality', 'Mortality'],
            yticklabels=['No Mortality', 'Mortality'])
plt.title(f'Confusion Matrix - {best_model_name}', fontsize=14, fontweight='bold')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
print("\nConfusion matrix saved as 'confusion_matrix.png'")

print("\nConfusion Matrix:")
print(cm)

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, best_y_pred, 
                          target_names=['No Mortality', 'Mortality']))

# ROC Curve
if best_y_proba is not None:
    fpr, tpr, thresholds = roc_curve(y_test, best_y_proba)
    roc_auc = roc_auc_score(y_test, best_y_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {best_model_name}', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
    print("\nROC curve saved as 'roc_curve.png'")

# ============================================================================
# 10. FEATURE IMPORTANCE (for tree-based models)
# ============================================================================

if best_model_name in ['Random Forest', 'Gradient Boosting', 'Decision Tree']:
    print("\n" + "="*80)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("="*80)
    
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 Most Important Features:")
    print(feature_importance.head(10).to_string(index=False))
    
    # Visualize top 15 features
    plt.figure(figsize=(10, 8))
    top_features = feature_importance.head(15)
    plt.barh(range(len(top_features)), top_features['importance'])
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('Importance')
    plt.title(f'Top 15 Feature Importances - {best_model_name}', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    print("\nFeature importance chart saved as 'feature_importance.png'")

# ============================================================================
# 11. HYPERPARAMETER TUNING (Random Forest)
# ============================================================================

print("\n" + "="*80)
print("HYPERPARAMETER TUNING - RANDOM FOREST")
print("="*80)

# Define parameter grid
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

print("\nPerforming Grid Search (this may take a few minutes)...")
grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring='f1',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train_scaled, y_train)

print(f"\nBest Parameters: {grid_search.best_params_}")
print(f"Best Cross-Validation F1 Score: {grid_search.best_score_:.4f}")

# Evaluate tuned model
tuned_model = grid_search.best_estimator_
y_pred_tuned = tuned_model.predict(X_test_scaled)

print("\nTuned Model Performance:")
print(f"  Accuracy: {accuracy_score(y_test, y_pred_tuned):.4f}")
print(f"  Precision: {precision_score(y_test, y_pred_tuned):.4f}")
print(f"  Recall: {recall_score(y_test, y_pred_tuned):.4f}")
print(f"  F1 Score: {f1_score(y_test, y_pred_tuned):.4f}")

# ============================================================================
# 12. SAVE MODEL AND ARTIFACTS
# ============================================================================

print("\n" + "="*80)
print("SAVING MODEL AND ARTIFACTS")
print("="*80)

import joblib

# Save the best tuned model
joblib.dump(tuned_model, 'tobacco_mortality_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print("\n✅ Model saved as 'tobacco_mortality_model.pkl'")
print("✅ Scaler saved as 'scaler.pkl'")

# Save feature names
with open('feature_names.txt', 'w') as f:
    f.write('\n'.join(X.columns))
print("✅ Feature names saved as 'feature_names.txt'")

# ============================================================================
# 13. PREDICTION FUNCTION
# ============================================================================

print("\n" + "="*80)
print("PREDICTION FUNCTION")
print("="*80)

def predict_mortality(input_data, model, scaler, feature_names):
    """
    Predict mortality for new data
    
    Parameters:
    - input_data: dict with feature values
    - model: trained model
    - scaler: fitted scaler
    - feature_names: list of feature names
    
    Returns:
    - prediction: 0 or 1
    - probability: probability of mortality
    """
    # Create dataframe from input
    input_df = pd.DataFrame([input_data])
    
    # Ensure all features are present
    for feature in feature_names:
        if feature not in input_df.columns:
            input_df[feature] = 0
    
    # Reorder columns to match training data
    input_df = input_df[feature_names]
    
    # Scale features
    input_scaled = scaler.transform(input_df)
    
    # Make prediction
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]
    
    return prediction, probability

# Example prediction
example_patient = {
    'age': 55,
    'cigarettes_per_day': 20,
    'years_smoking': 30,
    'tobacco_use_duration': 30,
    'pack_years': 30.0,
    'bmi': 28.5,
    'health_risk_score': 2,
    'has_diabetes': 1,
    'has_hypertension': 1,
    'has_heart_disease': 0,
    # Add encoded categorical features (set to 0 for now)
}

# Add remaining features as 0
for col in X.columns:
    if col not in example_patient:
        example_patient[col] = 0

prediction, probability = predict_mortality(example_patient, tuned_model, scaler, X.columns)

print("\n📊 Example Prediction:")
print(f"  Patient Profile: 55-year-old, smokes 20 cigarettes/day, 30 pack-years")
print(f"  Prediction: {'HIGH RISK' if prediction == 1 else 'LOW RISK'}")
print(f"  Mortality Probability: {probability:.2%}")

# ============================================================================
# 14. PROJECT SUMMARY
# ============================================================================

print("\n" + "="*80)
print("PROJECT SUMMARY")
print("="*80)

print(f"""
✅ PROJECT COMPLETED SUCCESSFULLY!

📊 Dataset Summary:
   - Total Samples: {len(df)}
   - Features: {X.shape[1]}
   - Mortality Rate: {y.mean():.2%}

🤖 Best Model: {best_model_name}
   - Accuracy: {results[best_model_name]['accuracy']:.4f}
   - Precision: {results[best_model_name]['precision']:.4f}
   - Recall: {results[best_model_name]['recall']:.4f}
   - F1 Score: {results[best_model_name]['f1']:.4f}
   - ROC-AUC: {results[best_model_name]['roc_auc']:.4f}

🎯 Tuned Model Performance:
   - F1 Score: {f1_score(y_test, y_pred_tuned):.4f}
   - Accuracy: {accuracy_score(y_test, y_pred_tuned):.4f}

📁 Saved Artifacts:
   - tobacco_mortality_model.pkl (trained model)
   - scaler.pkl (feature scaler)
   - feature_names.txt (feature list)
   - eda_visualizations.png
   - correlation_matrix.png
   - model_comparison.png
   - confusion_matrix.png
   - roc_curve.png
   - feature_importance.png

🚀 Next Steps:
   1. Deploy model using Flask/FastAPI
   2. Create web interface with Streamlit/Dash
   3. Set up monitoring pipeline
   4. Implement SHAP for explainability
   5. Schedule regular model retraining
""")

print("\n" + "="*80)
print("Thank you for using the Tobacco Mortality Prediction System!")
print("="*80)