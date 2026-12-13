"""
questions.py — 24 natural-language questions with hand-assigned answer sections.

WHY THIS EXISTS. The synthetic benchmark (evaluate.py) uses sentences from the
notes themselves as queries, which shares vocabulary with the answer and so
flatters lexical retrieval. These questions were written to be *paraphrased*:
they mostly avoid the exact words in the target heading, like a student who has
not read the notes would ask.

LABEL CAVEATS (read before trusting the numbers):
  * One author (me), one sitting, labels assigned from the table of headings. A
    question can have more than one defensible answer section; I listed the
    regex alternatives I consider acceptable.
  * n = 24, so every metric has a wide confidence interval.
  * I wrote the questions after reading the headings of the notes, so they are
    not independent of the corpus structure.

Format: (question, doc_prefix, heading_regex). A chunk is relevant when its file
stem starts with doc_prefix and its heading path matches heading_regex.
"""

from typing import List, Tuple

QUESTIONS: List[Tuple[str, str, str]] = [
    ("Why can a model that is right 99% of the time still be useless when positives are rare?", "12_", r"Accuracy"),
    ("Of all the patients who really have the disease, what fraction does my classifier flag?", "12_", r"Sensitivity|Precision and recall"),
    ("What does the area under the curve of true positive rate versus false positive rate tell me?", "12_", r"ROC"),
    ("How do I balance precision and recall in a single number?", "12_", r"F1"),
    ("Which regularizer can set some coefficients to exactly zero?", "06_", r"Ridge and Lasso"),
    ("How do I greedily add predictors one at a time starting from an empty model?", "06_", r"Forward"),
    ("How does R squared get penalized for adding more variables?", "06_", r"Adjusted"),
    ("How can I estimate the variability of a statistic by sampling my own data with replacement?", "05_", r"Bootstrap"),
    ("How do I split data into k parts and rotate which one is held out?", "05_", r"Cross Validation|K-Fold"),
    ("Why do we minimize cross entropy when fitting a classifier that outputs probabilities?", "04_", r"Likelihood|Log-Loss"),
    ("What function squashes a real-valued score into a number between zero and one?", "04_", r"Sigmoid"),
    ("How do I measure how mixed the classes are in a node of a decision tree?", "08_", r"Gini"),
    ("How does a regression tree decide where to cut a predictor?", "08_", r"Splits|RSS"),
    ("What is the margin in a support vector classifier?", "09_", r"SVM"),
    ("How can I compress many correlated variables into a few directions of greatest variance?", "11_", r"Principal Component"),
    ("How do I group unlabeled points into clusters around centers?", "11_", r"K-Means"),
    ("How do the weights of a network get updated using gradients of the loss?", "10_", r"Backward|Fundamentals|Understanding"),
    ("What must be true about the errors for ordinary least squares to be valid?", "03_", r"Assumptions"),
    ("What quantity is minimized to fit a straight line to data?", "03_", r"Least Square"),
    ("How do I fit a curved relationship using powers of a variable?", "07_", r"Polynomial"),
    ("How is the final project presentation graded across front end, back end, API and system design?", "14_", r"."),
    ("How do I hand in my own AI project repository?", "13_", r"Project 3|Submission"),
    ("How are true positives, false positives, true negatives and false negatives laid out in a table?", "12_", r"confusion matrix"),
    ("Which statistic estimates test error by penalizing training error for model size?", "06_", r"Cp|Adjusted"),
]
