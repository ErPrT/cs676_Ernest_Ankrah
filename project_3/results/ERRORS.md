# Natural-question misses at rank 1 (200-word chunks)

## bm25

- **How do I balance precision and recall in a single number?**
  - expected: `12_*` / `F1`; first correct at rank 2
  - returned: `12_classification_metrics > Classification Metrics > Choosing a metric`
- **How do I greedily add predictors one at a time starting from an empty model?**
  - expected: `06_*` / `Forward`; first correct at rank 2
  - returned: `06_model_selection > Lecture Notes: Model Selection and Related Concepts > 7. Adjusted $R^2$`
- **How do I split data into k parts and rotate which one is held out?**
  - expected: `05_*` / `Cross Validation|K-Fold`; first correct at rank 2
  - returned: `08_tree_based_model > Decision Tree Algorithm Lecture Notes > Homework`
- **How do I measure how mixed the classes are in a node of a decision tree?**
  - expected: `08_*` / `Gini`; first correct at rank 5
  - returned: `08_tree_based_model > Decision Tree Algorithm Lecture Notes > What is the Decision Tree Algorithm?`
- **How does a regression tree decide where to cut a predictor?**
  - expected: `08_*` / `Splits|RSS`; first correct at rank 2
  - returned: `08_tree_based_model > Decision Tree Algorithm Lecture Notes > Summary`
- **How do I group unlabeled points into clusters around centers?**
  - expected: `11_*` / `K-Means`; first correct at rank 2
  - returned: `03_linear_regression > Supervised Learning Overview > What data is good for linear regression? > Explanation:`
- **What quantity is minimized to fit a straight line to data?**
  - expected: `03_*` / `Least Square`; first correct at rank 117
  - returned: `07_going_beyond_linearity > Lecture Notes: Nonlinear and Polynomial Regression Models > What are the Assumptions for Polynomial Regression Model? > Differences from Linear Regression`
- **How do I fit a curved relationship using powers of a variable?**
  - expected: `07_*` / `Polynomial`; first correct at rank 2
  - returned: `03_linear_regression > Supervised Learning Overview > Linear Regression Model`
- **Which statistic estimates test error by penalizing training error for model size?**
  - expected: `06_*` / `Cp|Adjusted`; first correct at rank 4
  - returned: `05_sampling_and_bootstrap > Lecture Notes: Sampling, Bootstrap, and Cross Validation > Which Resampling Method Should You Use? > How many folds?`

9/24 questions missed at rank 1.

## hybrid

- **How do I balance precision and recall in a single number?**
  - expected: `12_*` / `F1`; first correct at rank 2
  - returned: `12_classification_metrics > Classification Metrics > Choosing a metric`
- **How do I greedily add predictors one at a time starting from an empty model?**
  - expected: `06_*` / `Forward`; first correct at rank 3
  - returned: `06_model_selection > Lecture Notes: Model Selection and Related Concepts > 7. Adjusted $R^2$`
- **How do I measure how mixed the classes are in a node of a decision tree?**
  - expected: `08_*` / `Gini`; first correct at rank 6
  - returned: `08_tree_based_model > Decision Tree Algorithm Lecture Notes > What is the Decision Tree Algorithm?`
- **How does a regression tree decide where to cut a predictor?**
  - expected: `08_*` / `Splits|RSS`; first correct at rank 2
  - returned: `08_tree_based_model > Decision Tree Algorithm Lecture Notes > Summary`
- **How do I group unlabeled points into clusters around centers?**
  - expected: `11_*` / `K-Means`; first correct at rank 2
  - returned: `03_linear_regression > Supervised Learning Overview > What data is good for linear regression? > Explanation:`
- **What quantity is minimized to fit a straight line to data?**
  - expected: `03_*` / `Least Square`; first correct at rank 120
  - returned: `04_classification > Introduction to Classification and Logistic Regression > 6. Logistic Regression Model > Loss Function`
- **How do I fit a curved relationship using powers of a variable?**
  - expected: `07_*` / `Polynomial`; first correct at rank 2
  - returned: `03_linear_regression > Supervised Learning Overview > Linear Regression Model`
- **Which statistic estimates test error by penalizing training error for model size?**
  - expected: `06_*` / `Cp|Adjusted`; first correct at rank 4
  - returned: `05_sampling_and_bootstrap > Lecture Notes: Sampling, Bootstrap, and Cross Validation > Which Resampling Method Should You Use?`

8/24 questions missed at rank 1.

