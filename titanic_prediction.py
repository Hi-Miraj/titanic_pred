import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
import xgboost as xgb
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class TitanicPredictor:
    def __init__(self):
        self.data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.feature_importance = {}
        
    def load_data(self, file_path):
        """Load the Titanic dataset"""
        print("Loading Titanic dataset...")
        self.data = pd.read_csv(file_path)
        print(f"Dataset shape: {self.data.shape}")
        print(f"Columns: {list(self.data.columns)}")
        return self.data
    
    def explore_data(self):
        """Explore the dataset and show basic statistics"""
        print("\n=== DATA EXPLORATION ===")
        print(f"Dataset shape: {self.data.shape}")
        print(f"Missing values:\n{self.data.isnull().sum()}")
        
        # Basic statistics
        print(f"\nSurvival rate: {self.data['Survived'].mean():.3f}")
        print(f"Survival by gender:")
        print(self.data.groupby('Sex')['Survived'].mean())
        print(f"\nSurvival by passenger class:")
        print(self.data.groupby('Pclass')['Survived'].mean())
        
        # Create visualizations
        self.create_visualizations()
    
    def create_visualizations(self):
        """Create exploratory data visualizations"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Titanic Dataset Analysis', fontsize=16, fontweight='bold')
        
        # Survival rate
        survival_rate = self.data['Survived'].value_counts(normalize=True)
        axes[0, 0].pie(survival_rate.values, labels=['Not Survived', 'Survived'], autopct='%1.1f%%')
        axes[0, 0].set_title('Overall Survival Rate')
        
        # Survival by gender
        gender_survival = self.data.groupby('Sex')['Survived'].mean()
        axes[0, 1].bar(gender_survival.index, gender_survival.values, color=['lightblue', 'lightpink'])
        axes[0, 1].set_title('Survival Rate by Gender')
        axes[0, 1].set_ylabel('Survival Rate')
        
        # Survival by passenger class
        class_survival = self.data.groupby('Pclass')['Survived'].mean()
        axes[0, 2].bar(class_survival.index, class_survival.values, color=['gold', 'silver', 'brown'])
        axes[0, 2].set_title('Survival Rate by Passenger Class')
        axes[0, 2].set_ylabel('Survival Rate')
        
        # Age distribution
        axes[1, 0].hist(self.data['Age'].dropna(), bins=30, alpha=0.7, color='skyblue')
        axes[1, 0].set_title('Age Distribution')
        axes[1, 0].set_xlabel('Age')
        axes[1, 0].set_ylabel('Frequency')
        
        # Fare distribution
        axes[1, 1].hist(self.data['Fare'], bins=30, alpha=0.7, color='lightgreen')
        axes[1, 1].set_title('Fare Distribution')
        axes[1, 1].set_xlabel('Fare')
        axes[1, 1].set_ylabel('Frequency')
        
        # Survival by age groups
        age_bins = [0, 12, 18, 35, 60, 100]
        age_labels = ['Child', 'Teen', 'Young Adult', 'Adult', 'Senior']
        self.data['AgeGroup'] = pd.cut(self.data['Age'], bins=age_bins, labels=age_labels, right=False)
        age_group_survival = self.data.groupby('AgeGroup')['Survived'].mean()
        axes[1, 2].bar(age_group_survival.index, age_group_survival.values, color='orange')
        axes[1, 2].set_title('Survival Rate by Age Group')
        axes[1, 2].set_ylabel('Survival Rate')
        axes[1, 2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('titanic_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def preprocess_data(self):
        """Preprocess the data for machine learning"""
        print("\n=== DATA PREPROCESSING ===")
        
        # Create a copy for preprocessing
        df = self.data.copy()
        
        # Feature engineering
        print("Performing feature engineering...")
        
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
        
        # Create fare per person
        df['FarePerPerson'] = df['Fare'] / df['FamilySize']
        
        # Extract deck from cabin
        df['Deck'] = df['Cabin'].str[0] if df['Cabin'].notna().any() else 'Unknown'
        df['Deck'] = df['Deck'].fillna('Unknown')
        df['Deck'] = df['Deck'].astype(str)
        
        # Create age groups
        df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 18, 35, 60, 100], 
                               labels=['Child', 'Teen', 'Young Adult', 'Adult', 'Senior'], right=False)
        df['AgeGroup'] = df['AgeGroup'].astype(str)
        
        # Handle missing values
        print("Handling missing values...")
        
        # Age - impute with median by title
        age_imputer = SimpleImputer(strategy='median')
        df['Age'] = age_imputer.fit_transform(df[['Age']])
        
        # Embarked - impute with mode
        df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
        
        # Fare - impute with median
        df['Fare'] = df['Fare'].fillna(df['Fare'].median())
        
        # Encode categorical variables
        print("Encoding categorical variables...")
        le_sex = LabelEncoder()
        le_embarked = LabelEncoder()
        le_title = LabelEncoder()
        le_deck = LabelEncoder()
        le_age_group = LabelEncoder()
        
        df['Sex_encoded'] = le_sex.fit_transform(df['Sex'])
        df['Embarked_encoded'] = le_embarked.fit_transform(df['Embarked'])
        df['Title_encoded'] = le_title.fit_transform(df['Title'])
        df['Deck_encoded'] = le_deck.fit_transform(df['Deck'])
        df['AgeGroup_encoded'] = le_age_group.fit_transform(df['AgeGroup'])
        
        # Select features for modeling
        feature_columns = [
            'Pclass', 'Sex_encoded', 'Age', 'SibSp', 'Parch', 'Fare',
            'Embarked_encoded', 'Title_encoded', 'FamilySize', 'IsAlone',
            'FarePerPerson', 'Deck_encoded', 'AgeGroup_encoded'
        ]
        
        X = df[feature_columns]
        y = df['Survived']
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale numerical features
        scaler = StandardScaler()
        numerical_features = ['Age', 'Fare', 'FamilySize', 'FarePerPerson']
        
        self.X_train_scaled = self.X_train.copy()
        self.X_test_scaled = self.X_test.copy()
        
        self.X_train_scaled[numerical_features] = scaler.fit_transform(self.X_train[numerical_features])
        self.X_test_scaled[numerical_features] = scaler.transform(self.X_test[numerical_features])
        
        print(f"Training set shape: {self.X_train.shape}")
        print(f"Test set shape: {self.X_test.shape}")
        print(f"Features used: {feature_columns}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def train_models(self):
        """Train multiple models"""
        print("\n=== MODEL TRAINING ===")
        
        # 1. Decision Tree
        print("Training Decision Tree...")
        dt_params = {
            'max_depth': [3, 5, 7, 10],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'criterion': ['gini', 'entropy']
        }
        
        dt = DecisionTreeClassifier(random_state=42)
        dt_grid = GridSearchCV(dt, dt_params, cv=5, scoring='accuracy', n_jobs=-1)
        dt_grid.fit(self.X_train_scaled, self.y_train)
        
        self.models['Decision Tree'] = dt_grid.best_estimator_
        print(f"Best Decision Tree parameters: {dt_grid.best_params_}")
        
        # 2. Random Forest
        print("Training Random Forest...")
        rf_params = {
            'n_estimators': [100, 200, 300],
            'max_depth': [5, 10, 15, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        
        rf = RandomForestClassifier(random_state=42)
        rf_grid = GridSearchCV(rf, rf_params, cv=5, scoring='accuracy', n_jobs=-1)
        rf_grid.fit(self.X_train_scaled, self.y_train)
        
        self.models['Random Forest'] = rf_grid.best_estimator_
        print(f"Best Random Forest parameters: {rf_grid.best_params_}")
        
        # 3. XGBoost
        print("Training XGBoost...")
        xgb_params = {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 5, 7, 10],
            'learning_rate': [0.01, 0.1, 0.2],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0]
        }
        
        xgb_model = xgb.XGBClassifier(random_state=42, eval_metric='logloss')
        xgb_grid = GridSearchCV(xgb_model, xgb_params, cv=5, scoring='accuracy', n_jobs=-1)
        xgb_grid.fit(self.X_train_scaled, self.y_train)
        
        self.models['XGBoost'] = xgb_grid.best_estimator_
        print(f"Best XGBoost parameters: {xgb_grid.best_params_}")
        
        # Store feature importance
        for name, model in self.models.items():
            if hasattr(model, 'feature_importances_'):
                self.feature_importance[name] = model.feature_importances_
    
    def evaluate_models(self):
        """Evaluate all models"""
        print("\n=== MODEL EVALUATION ===")
        
        results = {}
        
        for name, model in self.models.items():
            print(f"\n{name}:")
            
            # Make predictions
            y_pred = model.predict(self.X_test_scaled)
            y_pred_proba = model.predict_proba(self.X_test_scaled)[:, 1]
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            auc = roc_auc_score(self.y_test, y_pred_proba)
            
            # Cross-validation score
            cv_scores = cross_val_score(model, self.X_train_scaled, self.y_train, cv=5, scoring='accuracy')
            
            results[name] = {
                'accuracy': accuracy,
                'auc': auc,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
            
            print(f"  Accuracy: {accuracy:.4f}")
            print(f"  AUC: {auc:.4f}")
            print(f"  CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
            
            # Classification report
            print(f"  Classification Report:")
            print(classification_report(self.y_test, y_pred))
        
        # Create comparison plot
        self.plot_model_comparison(results)
        
        # Plot ROC curves
        self.plot_roc_curves(results)
        
        # Plot confusion matrices
        self.plot_confusion_matrices(results)
        
        return results
    
    def plot_model_comparison(self, results):
        """Plot model comparison"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Accuracy comparison
        models = list(results.keys())
        accuracies = [results[model]['accuracy'] for model in models]
        auc_scores = [results[model]['auc'] for model in models]
        
        bars1 = ax1.bar(models, accuracies, color=['skyblue', 'lightgreen', 'lightcoral'])
        ax1.set_title('Model Accuracy Comparison')
        ax1.set_ylabel('Accuracy')
        ax1.set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, acc in zip(bars1, accuracies):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{acc:.3f}', ha='center', va='bottom')
        
        # AUC comparison
        bars2 = ax2.bar(models, auc_scores, color=['skyblue', 'lightgreen', 'lightcoral'])
        ax2.set_title('Model AUC Comparison')
        ax2.set_ylabel('AUC')
        ax2.set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, auc in zip(bars2, auc_scores):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{auc:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_roc_curves(self, results):
        """Plot ROC curves for all models"""
        plt.figure(figsize=(10, 8))
        
        for name, result in results.items():
            fpr, tpr, _ = roc_curve(self.y_test, result['y_pred_proba'])
            plt.plot(fpr, tpr, label=f'{name} (AUC = {result["auc"]:.3f})', linewidth=2)
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves Comparison')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_confusion_matrices(self, results):
        """Plot confusion matrices for all models"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle('Confusion Matrices', fontsize=16, fontweight='bold')
        
        for i, (name, result) in enumerate(results.items()):
            cm = confusion_matrix(self.y_test, result['y_pred'])
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=['Not Survived', 'Survived'],
                       yticklabels=['Not Survived', 'Survived'],
                       ax=axes[i])
            axes[i].set_title(f'{name}\nAccuracy: {result["accuracy"]:.3f}')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_feature_importance(self):
        """Plot feature importance for models that support it"""
        if not self.feature_importance:
            print("No feature importance available for the trained models.")
            return
        
        n_models = len(self.feature_importance)
        fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 8))
        if n_models == 1:
            axes = [axes]
        
        feature_names = self.X_train.columns
        
        for i, (name, importance) in enumerate(self.feature_importance.items()):
            # Sort features by importance
            indices = np.argsort(importance)[::-1]
            
            axes[i].barh(range(len(indices)), importance[indices])
            axes[i].set_yticks(range(len(indices)))
            axes[i].set_yticklabels([feature_names[j] for j in indices])
            axes[i].set_xlabel('Feature Importance')
            axes[i].set_title(f'{name} - Feature Importance')
            axes[i].invert_yaxis()
        
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def make_predictions(self, passenger_data):
        """Make predictions for new passenger data"""
        print("\n=== MAKING PREDICTIONS ===")
        
        # Preprocess the new data (same preprocessing as training data)
        # This is a simplified version - in practice, you'd need to apply the same transformations
        
        best_model_name = max(self.models.keys(), 
                            key=lambda x: self.evaluate_models()[x]['accuracy'])
        best_model = self.models[best_model_name]
        
        print(f"Using best model: {best_model_name}")
        
        # For demonstration, let's make predictions on the test set
        predictions = best_model.predict(self.X_test_scaled)
        probabilities = best_model.predict_proba(self.X_test_scaled)[:, 1]
        
        # Create a results dataframe
        results_df = pd.DataFrame({
            'PassengerId': self.data.iloc[self.X_test.index]['PassengerId'],
            'Actual_Survived': self.y_test,
            'Predicted_Survived': predictions,
            'Survival_Probability': probabilities
        })
        
        print(f"Prediction results (first 10 passengers):")
        print(results_df.head(10))
        
        # Save predictions
        results_df.to_csv('titanic_predictions.csv', index=False)
        print(f"Predictions saved to 'titanic_predictions.csv'")
        
        return results_df

def main():
    """Main function to run the complete pipeline"""
    print("=== TITANIC SURVIVAL PREDICTION ===")
    print("Using XGBoost, Random Forest, and Decision Trees")
    print("=" * 50)
    
    # Initialize the predictor
    predictor = TitanicPredictor()
    
    # Load data
    data = predictor.load_data('Titanic-Dataset.csv')
    
    # Explore data
    predictor.explore_data()
    
    # Preprocess data
    predictor.preprocess_data()
    
    # Train models
    predictor.train_models()
    
    # Evaluate models
    results = predictor.evaluate_models()
    
    # Plot feature importance
    predictor.plot_feature_importance()
    
    # Make predictions
    predictions = predictor.make_predictions(None)
    
    # Summary
    print("\n=== SUMMARY ===")
    best_model = max(results.keys(), key=lambda x: results[x]['accuracy'])
    print(f"Best performing model: {best_model}")
    print(f"Best accuracy: {results[best_model]['accuracy']:.4f}")
    print(f"Best AUC: {results[best_model]['auc']:.4f}")
    
    print("\nAll models have been trained and evaluated successfully!")
    print("Check the generated plots and CSV files for detailed results.")

if __name__ == "__main__":
    main()
