# Titanic Survival Prediction

This project implements a comprehensive machine learning pipeline to predict survival on the Titanic using three different algorithms: **XGBoost**, **Random Forest**, and **Decision Trees**.

## Features

### 🎯 **Multiple ML Models**
- **XGBoost**: Gradient boosting algorithm with hyperparameter tuning
- **Random Forest**: Ensemble method with cross-validation
- **Decision Tree**: Simple but interpretable model

### 📊 **Comprehensive Analysis**
- **Data Exploration**: Statistical analysis and visualizations
- **Feature Engineering**: Advanced feature creation and selection
- **Model Comparison**: Performance metrics and visualizations
- **Feature Importance**: Understanding what drives predictions

### 🔧 **Advanced Preprocessing**
- Missing value imputation
- Categorical encoding
- Feature scaling
- Cross-validation
- Hyperparameter optimization

## Dataset

The project uses the classic Titanic dataset with the following features:
- **PassengerId**: Unique identifier
- **Survived**: Target variable (0 = No, 1 = Yes)
- **Pclass**: Passenger class (1, 2, 3)
- **Name**: Passenger name
- **Sex**: Gender (male/female)
- **Age**: Age (with missing values handled)
- **SibSp**: Number of siblings/spouses aboard
- **Parch**: Number of parents/children aboard
- **Ticket**: Ticket number
- **Fare**: Passenger fare
- **Cabin**: Cabin number
- **Embarked**: Port of embarkation (C, Q, S)

## Installation

1. **Clone or download the project files**
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Quick Start
Simply run the main script:
```bash
python titanic_prediction.py
```

### What the Script Does

1. **Loads the Titanic dataset** (`Titanic-Dataset.csv`)
2. **Explores the data** with statistical analysis and visualizations
3. **Preprocesses the data**:
   - Handles missing values
   - Creates new features (Title, FamilySize, IsAlone, etc.)
   - Encodes categorical variables
   - Scales numerical features
4. **Trains three models** with hyperparameter optimization:
   - Decision Tree
   - Random Forest
   - XGBoost
5. **Evaluates all models** using multiple metrics:
   - Accuracy
   - AUC-ROC
   - Cross-validation scores
   - Classification reports
6. **Generates visualizations**:
   - Data exploration plots
   - Model comparison charts
   - ROC curves
   - Confusion matrices
   - Feature importance plots
7. **Saves results** to CSV files

## Output Files

The script generates several output files:

### 📈 **Visualizations**
- `titanic_analysis.png`: Data exploration plots
- `model_comparison.png`: Model performance comparison
- `roc_curves.png`: ROC curves for all models
- `confusion_matrices.png`: Confusion matrices
- `feature_importance.png`: Feature importance analysis

### 📄 **Data Files**
- `titanic_predictions.csv`: Prediction results with probabilities

## Model Performance

The models are evaluated using Accuracy, AUC-ROC, 5-fold Cross-Validation (mean ± 2×std), and full classification reports. Below are the results from a full run on this repository (891 rows):

- **Decision Tree**: Accuracy = 0.7542, AUC = 0.7642, CV = 0.8119 (± 0.1228)
- **Random Forest**: Accuracy = 0.7933, AUC = 0.8427, CV = 0.8386 (± 0.1058)
- **XGBoost**: Accuracy = 0.7877, AUC = 0.8469, CV = 0.8301 (± 0.1226)

Observations:
- Random Forest achieved the best accuracy; XGBoost achieved the best AUC.
- Class imbalance and differing misclassification costs are evident: precision/recall for class 1 (Survived) are lower than for class 0.

## Feature Engineering

The pipeline creates several new features:
- **Title**: Extracted from passenger names (Mr, Mrs, Miss, Master, Rare)
- **FamilySize**: Total family members aboard
- **IsAlone**: Whether passenger is traveling alone
- **FarePerPerson**: Fare divided by family size
- **Deck**: Extracted from cabin information
- **AgeGroup**: Age categorized into groups

## Customization

You can easily modify the script to:
- Add new features
- Try different algorithms
- Adjust hyperparameter search spaces
- Change evaluation metrics
- Modify visualization styles

## Requirements

- Python 3.7+
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- xgboost

## Research-style Report

### Abstract
We build three classifiers (Decision Tree, Random Forest, XGBoost) to predict survival on the RMS Titanic using the canonical dataset (n = 891). Feature engineering includes name-title extraction, family size, isolation indicator, fare-per-person, deck letter, and age grouping. Models are evaluated with hold-out accuracy, AUC-ROC, and 5-fold cross-validation. Random Forest attains the highest accuracy (0.7933), while XGBoost yields the highest AUC (0.8469).

### Dataset and Preprocessing
- Records: 891; Features: 12
- Missing values: Age (177), Cabin (687), Embarked (2)
- Imputation: median for Age and Fare; mode for Embarked
- Encoding: label encoding for Sex, Embarked, Title, Deck, AgeGroup
- Scaling: Standardization of continuous features

### Feature Engineering
- Title extracted from `Name` and consolidated (Mr, Mrs, Miss, Master, Rare)
- `FamilySize = SibSp + Parch + 1` and `IsAlone = 1[FamilySize==1]`
- `FarePerPerson = Fare / FamilySize`
- `Deck` from first character of `Cabin` (Unknown if missing)
- `AgeGroup` via binning

### Experimental Setup
- Split: 80/20 stratified train/test
- Models: DecisionTreeClassifier (grid search), RandomForestClassifier (grid search), XGBClassifier (grid search)
- Metrics: Accuracy, AUC-ROC, 5-fold CV (mean ± 2×std)

### Results
- Decision Tree: Accuracy 0.7542, AUC 0.7642, CV 0.8119 (± 0.1228)
- Random Forest: Accuracy 0.7933, AUC 0.8427, CV 0.8386 (± 0.1058)
- XGBoost: Accuracy 0.7877, AUC 0.8469, CV 0.8301 (± 0.1226)

Confusion matrices, ROC curves, and feature importances are saved as figures (see Figures section).

### Discussion
- Feature importance indicates `Sex`, `Pclass`, `Age`, and family-derived features are most predictive, aligning with prior literature.
- XGBoost’s superior AUC suggests better ranking of positives; Random Forest’s accuracy edge reflects threshold-specific performance.
- Limitations: small dataset, many missing cabins, and potential data leakage risks mitigated by simple encodings and stratified split.

### Conclusion
Ensemble tree methods perform strongly on Titanic survival prediction. Random Forest offers the best accuracy on the evaluated split, while XGBoost slightly improves AUC. Future work includes calibration, cost-sensitive learning, and stacking/blending.

### Reproducibility
Run:
```bash
pip install -r requirements.txt
python titanic_prediction.py
```
Artifacts are written to the project directory.

### Figures
- `titanic_analysis.png`: Exploratory plots
- `model_comparison.png`: Accuracy vs AUC comparison
- `roc_curves.png`: ROC curves for all models
- `confusion_matrices.png`: Confusion matrices
- `feature_importance.png`: Feature importance (tree-based models)

## Contributing

Feel free to:
- Add new algorithms
- Improve feature engineering
- Enhance visualizations
- Optimize performance
- Add new evaluation metrics

## License

This project is open source and available under the MIT License.
