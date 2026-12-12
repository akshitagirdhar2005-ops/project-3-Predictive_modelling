# Student Performance Predictor

Predict whether a student will pass or fail using attendance, study habits and marks, with Decision Tree, Logistic Regression and Random Forest models.

**Experiment 3, CET3001 Educational Data Mining and Learning Analytics, VIT Bhopal**

---

## About the project

If a teacher knows early that a student is likely to fail, there is still time to help. That is the idea behind this project. It looks at six things about each student (attendance, study hours, previous marks, assignment score, quiz score and LMS logins) and predicts a simple result: pass or fail.

The program loads a student dataset, splits it into training and testing parts, trains three models, compares them, and then explains which factors mattered most. It saves five graphs and a few result files, so the output can go straight into a report.

## Aim

To build and compare machine learning models that predict student performance, and to understand which factors affect the result the most. This follows the four tasks in the syllabus:

1. Split the dataset into training and testing sets.
2. Choose suitable algorithms (decision tree, logistic regression).
3. Train the models and check them with accuracy and F1-score.
4. Interpret the results, including feature importance.

## Software used

| Software | What it does here |
|---|---|
| Python 3 | Main language of the project |
| NumPy | Creates the sample data and does the maths |
| Pandas | Loads, cleans and stores the data and result tables |
| Scikit-learn | Splitting, the three models and the evaluation metrics |
| Matplotlib | Draws and saves the graphs |
| Seaborn | Confusion matrices and cleaner chart styling |
| VS Code (or any Python IDE) | Opening and running `main.py` |

## How to run

1. Download or clone this repository and open the folder in VS Code.
2. Open `main.py` and press **Run**.

That is all. On the first run, `main.py` downloads any missing libraries by itself, so you need internet for a minute or two. After that it works offline.

Or from a terminal inside the project folder:

```bash
python main.py
```

Graphs are saved in `outputs/graphs/` and tables in `outputs/results/`.

### Using your own dataset

Open `config.py`, set `CSV_PATH` to your file and `TARGET_COLUMN` to the column you want to predict (1 = pass, 0 = fail). Text columns are converted to numbers automatically.

## Folder structure

```
exp3_predictive_modeling/
├── main.py                  # start here, runs everything
├── config.py                # settings (split ratio, CSV path, target column)
├── requirements.txt
├── backend/                 # data and machine learning
│   ├── data_generation.py
│   ├── data_loader.py
│   ├── data_splitting.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   ├── feature_importance.py
│   └── student_predictor.py
├── frontend/                # one file per graph
│   ├── plot_model_comparison.py
│   ├── plot_confusion_matrix.py
│   ├── plot_roc_curve.py
│   ├── plot_feature_importance.py
│   └── plot_decision_tree.py
├── utils/
│   └── dependency_installer.py   # installs missing libraries
├── data/                    # dataset CSV
├── outputs/
│   ├── graphs/              # 5 saved graphs (PNG)
│   └── results/             # metrics table, report, interpretation
└── docs/
    └── aim_and_report.md
```

## Methodology

1. **Get the data.** Six input features and one answer column, `result` (1 = pass, 0 = fail). If no dataset is given, the program generates one. Missing rows are dropped and text is turned into numbers.
2. **Split it.** 80% for training, 20% for testing, keeping the same pass and fail mix in both. A fixed seed makes the results repeatable.
3. **Train three models.** Decision Tree, Logistic Regression and Random Forest.
4. **Test them.** Accuracy, precision, recall, F1-score and 5-fold cross-validation on data the models have never seen.
5. **Make sense of it.** Feature importance and Logistic Regression coefficients show what pushes a student towards passing or failing.
6. **Save everything.** Five graphs and four result files.

## System architecture

```mermaid
flowchart TD
    U[utils: dependency_installer.py] --> M
    M[main.py + config.py] --> B

    subgraph B[Backend: data and machine learning]
        direction LR
        B1[Data<br/>data_generation, data_loader] --> B2[Split<br/>data_splitting] --> B3[Train<br/>model_training] --> B4[Evaluate<br/>model_evaluation, feature_importance]
    end

    B --> F

    subgraph F[Frontend: one file per graph]
        direction LR
        F1[Comparison] --- F2[Confusion matrix] --- F3[ROC curve] --- F4[Feature importance] --- F5[Decision tree]
    end

    F --> S1[(data/)]
    F --> S2[(outputs/graphs/)]
    F --> S3[(outputs/results/)]
```

## Algorithms

**Decision Tree.** Works like twenty questions. It keeps asking yes or no questions about the features ("is attendance above 72?") until it reaches a pass or fail answer. Each split is chosen to make the groups as pure as possible, measured by Gini impurity. Depth is limited to 4 so the tree stays readable.

**Logistic Regression.** Gives every feature a weight, adds them up and squeezes the total into a probability between 0 and 1 using the sigmoid function: `P(pass) = 1 / (1 + e^(-z))`. A positive weight raises the chance of passing, a negative one lowers it, which makes the model easy to explain.

**Random Forest.** Builds 200 decision trees on random samples of the data and lets them vote. It is more reliable than a single tree and also gives feature importance.

**Evaluation metrics**

| Metric | Formula | Meaning |
|---|---|---|
| Accuracy | (TP + TN) / all | Share of correct predictions |
| Precision | TP / (TP + FP) | Of predicted passes, how many really passed |
| Recall | TP / (TP + FN) | Of real passes, how many were found |
| F1-score | 2 x P x R / (P + R) | Balance of precision and recall |

## Flowchart

```mermaid
flowchart TD
    A([Start]) --> B[Install missing libraries]
    B --> C{Own CSV given?}
    C -- yes --> D[Load your CSV]
    C -- no --> E[Generate sample data]
    D --> F[Clean the data]
    E --> F
    F --> G[Split 80% train, 20% test]
    G --> H[Train three models]
    H --> I[Evaluate on the test set]
    I --> J[Interpret the results]
    J --> K[Save graphs and result files]
    K --> L[Predict for a new student]
    L --> M([End])
```

## Results

On the sample dataset (600 students, fixed seed), the models score as follows:

| Model | Accuracy | Precision | Recall | F1-score | 5-fold CV F1 |
|---|---|---|---|---|---|
| Decision Tree | 0.758 | 0.915 | 0.692 | 0.788 | 0.845 |
| Logistic Regression | 0.883 | 0.890 | 0.936 | 0.912 | 0.874 |
| Random Forest | 0.850 | 0.895 | 0.872 | 0.883 | 0.856 |

Logistic Regression came out best (F1 = 0.912, AUC = 0.94). In the Random Forest, the strongest predictors were previous marks, quiz score and assignment score, while LMS logins mattered least.

The graphs are in [`outputs/graphs/`](outputs/graphs): model comparison, confusion matrices, ROC curves, feature importance and the decision tree.

## What I learned

- Accuracy alone can hide problems, so checking F1-score and the confusion matrix matters.
- A simple model like Logistic Regression can beat a more complex one on clean, well-behaved data.
- Models like this can flag students who may need help early, but they are a support for teachers, not a replacement for them.

## Author

Akshita Girdhar, B.Tech CSE (Ed-Tech), VIT Bhopal
