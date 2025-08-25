import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import xgboost as xgb
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

def load_and_explore_data():
    """Load and explore the Titanic dataset"""
    print("=== TITANIC SURVIVAL PREDICTION ===")
    print("Loading Titanic dataset...")
    
    # Load data
    data = pd.read_csv('Titanic-Dataset.csv')
    print(f"Dataset shape: {data.shape}")
    print(f"Columns: {list(data.columns)}")
    
    # Basic statistics
    print(f"\nSurvival rate: {data['Survived'].mean():.3f}")
    print(f"Survival by gender:")
    print(data.groupby('Sex')['Survived'].mean())
    print(f"\nSurvival by passenger class:")
    print(data.groupby('Pclass')['Survived'].mean())
    
    return data

def preprocess_data(data):
    """Preprocess the data for machine learning"""
    print("\n=== DATA PREPROCESSING ===")
    
    df = data.copy()
    
    # Feature engineering
    print("Creating new features...")
    
    # Extract title from name
    df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    title_mapping = {
        "Mr": "Mr", "Miss": "Miss", "Mrs": "Mrs", "Master": "Master",
        "Dr": "Rare", "Rev": "Rare", "Col": "Rare", "Major": "Rare",
        "Mlle": "Miss", "Countess": "Rare", "Ms": "Miss", "Lady": "Rare",
        "Jonkheer": "Rare", "Don": "Rare", "Mme": "Mrs", "Capt": "Rare",
        "Sir": "Rare"
    }
    df['Title'] = df['Title'].map(title_mapping)
    
    # Create family size feature
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    
    # Handle missing values
    print("Handling missing values...")
    
    # Age - impute with median
    df['Age'] = df['Age'].fillna(df['Age'].median())
    
    # Embarked - impute with mode
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    
    # Fare - impute with median
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    
    # Encode categorical variables
    print("Encoding categorical variables...")
    le_sex = LabelEncoder()
    le_embarked = LabelEncoder()
    le_title = LabelEncoder()
    
    df['Sex_encoded'] = le_sex.fit_transform(df['Sex'])
    df['Embarked_encoded'] = le_embarked.fit_transform(df['Embarked'])
    df['Title_encoded'] = le_title.fit_transform(df['Title'])
    
    # Select features for modeling
    feature_columns = [
        'Pclass', 'Sex_encoded', 'Age', 'SibSp', 'Parch', 'Fare',
        'Embarked_encoded', 'Title_encoded', 'FamilySize', 'IsAlone'
    ]
    
    X = df[feature_columns]
    y = df['Survived']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale numerical features
    scaler = StandardScaler()
    numerical_features = ['Age', 'Fare', 'FamilySize']
    
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    
    X_train_scaled[numerical_features] = scaler.fit_transform(X_train[numerical_features])
    X_test_scaled[numerical_features] = scaler.transform(X_test[numerical_features])
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    print(f"Features used: {feature_columns}")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, feature_columns

def train_models(X_train, y_train):
    """Train multiple models"""
    print("\n=== MODEL TRAINING ===")
    
    models = {}
    
    # 1. Decision Tree
    print("Training Decision Tree...")
    dt = DecisionTreeClassifier(max_depth=5, random_state=42)
    dt.fit(X_train, y_train)
    models['Decision Tree'] = dt
    
    # 2. Random Forest
    print("Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    rf.fit(X_train, y_train)
    models['Random Forest'] = rf
    
    # 3. XGBoost
    print("Training XGBoost...")
    xgb_model = xgb.XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
    xgb_model.fit(X_train, y_train)
    models['XGBoost'] = xgb_model
    
    return models

def evaluate_models(models, X_test, y_test, feature_columns):
    """Evaluate all models"""
    print("\n=== MODEL EVALUATION ===")
    
    results = {}
    
    for name, model in models.items():
        print(f"\n{name}:")
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        cv_scores = cross_val_score(model, X_test, y_test, cv=5, scoring='accuracy')
        
        results[name] = {
            'accuracy': accuracy,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'y_pred': y_pred
        }
        
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Classification report
        print(f"  Classification Report:")
        print(classification_report(y_test, y_pred))
    
    # Create comparison plot
    plot_model_comparison(results)
    
    # Plot confusion matrices
    plot_confusion_matrices(results, y_test)
    
    # Plot feature importance
    plot_feature_importance(models, feature_columns)
    
    return results

def plot_model_comparison(results):
    """Plot model comparison"""
    plt.figure(figsize=(10, 6))
    
    models = list(results.keys())
    accuracies = [results[model]['accuracy'] for model in models]
    
    bars = plt.bar(models, accuracies, color=['skyblue', 'lightgreen', 'lightcoral'])
    plt.title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1)
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{acc:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('model_comparison_simple.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_confusion_matrices(results, y_test):
    """Plot confusion matrices for all models"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Confusion Matrices', fontsize=16, fontweight='bold')
    
    for i, (name, result) in enumerate(results.items()):
        cm = confusion_matrix(y_test, result['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Not Survived', 'Survived'],
                   yticklabels=['Not Survived', 'Survived'],
                   ax=axes[i])
        axes[i].set_title(f'{name}\nAccuracy: {result["accuracy"]:.3f}')
        axes[i].set_xlabel('Predicted')
        axes[i].set_ylabel('Actual')
    
    plt.tight_layout()
    plt.savefig('confusion_matrices_simple.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_feature_importance(models, feature_columns):
    """Plot feature importance for models that support it"""
    n_models = len([m for m in models.values() if hasattr(m, 'feature_importances_')])
    if n_models == 0:
        print("No feature importance available for the trained models.")
        return
    
    fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 8))
    if n_models == 1:
        axes = [axes]
    
    i = 0
    for name, model in models.items():
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
            indices = np.argsort(importance)[::-1]
            
            axes[i].barh(range(len(indices)), importance[indices])
            axes[i].set_yticks(range(len(indices)))
            axes[i].set_yticklabels([feature_columns[j] for j in indices])
            axes[i].set_xlabel('Feature Importance')
            axes[i].set_title(f'{name} - Feature Importance')
            axes[i].invert_yaxis()
            i += 1
    
    plt.tight_layout()
    plt.savefig('feature_importance_simple.png', dpi=300, bbox_inches='tight')
    plt.show()

def make_predictions(models, X_test, y_test, data):
    """Make predictions and save results"""
    print("\n=== MAKING PREDICTIONS ===")
    
    # Find best model
    best_model_name = max(models.keys(), 
                        key=lambda x: accuracy_score(y_test, models[x].predict(X_test)))
    best_model = models[best_model_name]
    
    print(f"Using best model: {best_model_name}")
    
    # Make predictions
    predictions = best_model.predict(X_test)
    probabilities = best_model.predict_proba(X_test)[:, 1]
    
    # Create results dataframe
    results_df = pd.DataFrame({
        'PassengerId': data.iloc[X_test.index]['PassengerId'],
        'Actual_Survived': y_test,
        'Predicted_Survived': predictions,
        'Survival_Probability': probabilities
    })
    
    print(f"Prediction results (first 10 passengers):")
    print(results_df.head(10))
    
    # Save predictions
    results_df.to_csv('titanic_predictions_simple.csv', index=False)
    print(f"Predictions saved to 'titanic_predictions_simple.csv'")
    
    return results_df

def main():
    """Main function to run the complete pipeline"""
    # Load and explore data
    data = load_and_explore_data()
    
    # Preprocess data
    X_train, X_test, y_train, y_test, feature_columns = preprocess_data(data)
    
    # Train models
    models = train_models(X_train, y_train)
    
    # Evaluate models
    results = evaluate_models(models, X_test, y_test, feature_columns)
    
    # Make predictions
    predictions = make_predictions(models, X_test, y_test, data)
    
    # Summary
    print("\n=== SUMMARY ===")
    best_model = max(results.keys(), key=lambda x: results[x]['accuracy'])
    print(f"Best performing model: {best_model}")
    print(f"Best accuracy: {results[best_model]['accuracy']:.4f}")
    
    print("\nAll models have been trained and evaluated successfully!")
    print("Check the generated plots and CSV files for detailed results.")

if __name__ == "__main__":
    main()
