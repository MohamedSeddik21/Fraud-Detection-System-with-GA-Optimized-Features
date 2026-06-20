# Fraud Detection System with GA-Optimized Features

## Overview

This project implements an **intelligent fraud detection system** for credit card transactions using a combination of **Genetic Algorithm (GA)** for feature optimization and **Random Forest classifier** for prediction. The system leverages advanced machine learning techniques to identify fraudulent transactions with high accuracy and reliability.

## Project Objective

The primary objective is to develop a robust fraud detection model that:
- Identifies fraudulent credit card transactions from legitimate ones
- Optimizes feature selection using Genetic Algorithms to improve model performance
- Handles class imbalance in the dataset
- Provides comprehensive evaluation metrics (accuracy, F1-score, confusion matrix)

## Dataset

**File:** `creditcard.csv`

- Contains credit card transaction records with multiple features
- Target variable: `Class` (0 = legitimate, 1 = fraudulent)
- Highly imbalanced dataset with far more legitimate transactions than fraudulent ones

## Technology Stack

- **Python 3.x**
- **Data Processing:** pandas, NumPy
- **Machine Learning:** scikit-learn, scikit-genetic
- **Feature Engineering:** sklearn ColumnTransformer, OneHotEncoder
- **Model Selection:** train_test_split, StratifiedKFold
- **Metrics:** confusion_matrix, accuracy_score, f1_score

## Project Workflow

### 1. **Data Preprocessing**
   - Load dataset from CSV file
   - Check for null values and duplicates
   - Remove duplicates if found
   - Separate features (X) and target variable (y)

### 2. **Class Imbalance Handling**
   - Analyze class distribution
   - Apply Random Under-sampling technique to balance the dataset
   - Visualize balanced class distribution

### 3. **Data Splitting**
   - Split balanced data into training (80%) and testing (20%) sets
   - Use stratified splitting to maintain class distribution

### 4. **Feature Optimization with Genetic Algorithm**
   - Initialize Random Forest classifier (100 estimators, max_depth=10)
   - Apply GAFeatureSelectionCV with:
     - 5-fold Stratified Cross-Validation
     - ROC-AUC scoring metric
     - Population size: 30
     - Generations: 15
   - Select optimal features for improved performance

### 5. **Model Training**
   - Train Random Forest classifier on selected features
   - Hyperparameters: 100 estimators, max_depth=10
   - Use training set for model fitting

### 6. **Model Evaluation**
   - Generate predictions on test set
   - Calculate confusion matrix
   - Compute accuracy score
   - Compute F1 score

## Key Features

✅ **Genetic Algorithm Optimization:** Automatically selects the most relevant features for fraud detection  
✅ **Imbalanced Data Handling:** Uses Random Under-sampling to address class imbalance  
✅ **Robust Evaluation:** Multiple metrics (accuracy, F1-score, confusion matrix)  
✅ **Scalable Architecture:** Uses scikit-learn's parallel processing (n_jobs=-1)  
✅ **Cross-Validation:** Implements 5-fold stratified cross-validation for robust model assessment  

## Installation & Setup

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Required Libraries
```bash
pip install pandas numpy scikit-learn scikit-genetic imbalanced-learn
```

### Running the Project
1. Ensure `creditcard.csv` is in the same directory as the notebook
2. Open the Jupyter notebook: `Fraud Detection System with GA-Optimized Features.ipynb`
3. Execute cells sequentially to run the analysis

## Model Performance

The model is evaluated using the following metrics:

- **Confusion Matrix:** Shows True Positives, True Negatives, False Positives, False Negatives
- **Accuracy Score:** Percentage of correct predictions
- **F1 Score:** Harmonic mean of precision and recall, useful for imbalanced datasets

## Expected Outputs

After running the notebook, you will obtain:
1. Dataset overview and quality checks
2. Class distribution visualization (before and after balancing)
3. Selected features from GA optimization
4. Model predictions on test set
5. Confusion matrix
6. Accuracy and F1 scores

## Project Structure

```
Expert systems project/
├── README.md                                    # This file
├── creditcard.csv                               # Credit card transactions dataset
├── Fraud Detection System with GA-Optimized Features.ipynb  # Main Jupyter notebook
├── ES.pdf                                       # Additional documentation
└── Team12.zip                                   # Project materials archive
```

## Key Components Explained

### Random Forest Classifier
- Ensemble learning method that combines multiple decision trees
- Robust to outliers and handles non-linear relationships
- Provides feature importance scores

### Genetic Algorithm for Feature Selection
- Evolutionary algorithm inspired by natural selection
- Evaluates different feature combinations across generations
- Optimizes for ROC-AUC score to find best performing features
- Reduces model complexity and improves generalization

### Random Under-sampling
- Technique to balance imbalanced classes
- Removes majority class samples to match minority class
- Prevents model bias towards majority class

## Performance Considerations

- **Computational Cost:** GA optimization is computationally intensive; execution may take several minutes
- **Memory Usage:** Parallel processing (n_jobs=-1) uses all available CPU cores
- **Cross-Validation:** 5-fold CV with GA may require extended runtime

## Future Improvements

- Experiment with other sampling techniques (SMOTE, class weights)
- Implement hyperparameter tuning for Random Forest
- Integrate other classifiers (XGBoost, LightGBM) for comparison
- Deploy model as REST API for real-time fraud detection
- Implement model persistence for production use

## References

- scikit-learn Documentation: https://scikit-learn.org/
- scikit-genetic Documentation: https://scikit-genetic.readthedocs.io/
- Imbalanced-learn Documentation: https://imbalanced-learn.org/

## Author

**Team 12** - Expert Systems Project

## License

This project is provided as-is for educational and research purposes.

---

**Last Updated:** 2026-06-20
