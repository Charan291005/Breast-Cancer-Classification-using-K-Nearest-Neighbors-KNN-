# AI-ML Assignment 4: Breast Cancer Classification using K-Nearest Neighbors (KNN)

## Objective
Develop a K-Nearest Neighbors (KNN) classification model to predict whether a breast tumor is malignant (M) or benign (B) using diagnostic measurements.

## Dataset Link
Breast Cancer Wisconsin Diagnostic Dataset (Kaggle): https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data

For reproducibility in this repository, the code loads an equivalent Breast Cancer Wisconsin diagnostic dataset from a public GitHub raw CSV: https://raw.githubusercontent.com/kairess/breast_cancer_prediction/master/data.csv

## Libraries Used
- pandas
- scikit-learn
- matplotlib
- seaborn

## Methodology
1. Loaded the Breast Cancer Wisconsin Diagnostic dataset using pandas.
2. Identified numerical diagnostic features as input and the "diagnosis" label (M/B) as the target variable.
3. Removed the unnecessary ID and unnamed columns and checked for missing values.
4. Dropped rows containing missing values to ensure KNN can be applied without NaNs.
5. Encoded the target variable (M for malignant as 1, B for benign as 0).
6. Applied standardization to all feature values to ensure fair distance-based comparisons for KNN.
7. Split the dataset into 80% training and 20% testing.
8. Trained a K-Nearest Neighbors classifier with k = 5 on the scaled training data.
9. Predicted tumor classes for the test set and evaluated performance using Accuracy, Precision, Recall, and F1-Score.
10. Generated a confusion matrix to visualize correct and incorrect classifications.

## Results
- Accuracy: 0.9561
- Precision: 0.9744
- Recall: 0.9048
- F1-Score: 0.9383

The confusion matrix shows that most malignant and benign tumors are correctly classified, with relatively few misclassifications.

## Conclusion
The KNN classifier with k = 5 performs well on the Breast Cancer Wisconsin Diagnostic dataset, achieving high accuracy and balanced precision and recall. Feature scaling is crucial for KNN since the algorithm is distance-based; without standardization, features with larger numerical ranges could skew the distance calculations and degrade performance. A key limitation of KNN is its sensitivity to the choice of k and to noisy or high-dimensional data, and it can be computationally expensive for large datasets because predictions require comparing each test instance to many training instances.
