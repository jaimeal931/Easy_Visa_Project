# EasyVisa: Visa Certification Prediction

<a href="https://colab.research.google.com/github/jaimeal931/Easy_Visa_Project/blob/main/EasyVisa_Project_Notebook.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

Ensemble classification model that predicts whether a US work visa application will be certified or denied, and identifies the applicant and employer attributes that drive the decision. Six algorithms are compared on original, oversampled, and undersampled data, and the best candidates are tuned with randomized search.

## Table of contents

- [Business context](#business-context)
- [Data](#data)
- [Methodology](#methodology)
- [Exploratory analysis findings](#exploratory-analysis-findings)
- [Model comparison](#model-comparison)
- [Hyperparameter tuning](#hyperparameter-tuning)
- [Final model](#final-model)
- [Applicant profile](#applicant-profile)
- [How to run the project](#how-to-run-the-project)
- [Limitations and next steps](#limitations-and-next-steps)
- [Tech stack](#tech-stack)
- [Author](#author)

## Business context

US companies face a high demand for talent and hire both locally and abroad. The Immigration and Nationality Act (INA) allows foreign workers to come to the United States on a temporary or permanent basis, while protecting US workers from adverse effects on wages and working conditions. These programs are administered by the Office of Foreign Labor Certification (OFLC).

In fiscal year 2016 the OFLC processed 775,979 employer applications for 1,699,957 positions, nine percent more than the year before. Reviewing every case by hand is becoming unmanageable, so the OFLC hired the firm EasyVisa to build a data-driven solution that:

1. Facilitates the visa approval process by shortlisting the candidates with higher chances of certification.
2. Recommends a suitable applicant profile, based on the drivers that significantly influence the case status.

## Data

The dataset (`EasyVisa.csv`) contains 25,480 visa applications and 12 variables, with no missing values and no duplicates. About two thirds of the cases were certified (17,018, or 66.8%) and one third were denied (8,462, or 33.2%).

| Variable | Description |
|---|---|
| `case_id` | ID of each visa application |
| `continent` | Continent of the employee |
| `education_of_employee` | Education level of the employee (High School, Bachelor's, Master's, Doctorate) |
| `has_job_experience` | Does the employee have any job experience? (Y/N) |
| `requires_job_training` | Does the employee require any job training? (Y/N) |
| `no_of_employees` | Number of employees in the employer's company |
| `yr_of_estab` | Year in which the employer's company was established |
| `region_of_employment` | Intended region of employment in the US |
| `prevailing_wage` | Average wage paid to similarly employed workers in the same occupation and area |
| `unit_of_wage` | Unit of the prevailing wage (Hour, Week, Month, Year) |
| `full_time_position` | Is the position full-time? (Y/N) |
| `case_status` | Target variable. Was the visa certified or denied? |

> The data file is not included in this repository. See [How to run the project](#how-to-run-the-project).

## Methodology

1. **Data review**: shape, data types, duplicates, and descriptive statistics.
2. **Data cleaning**: 33 records had a negative number of employees and were converted to their absolute value. `case_id` was dropped because it is unique per row.
3. **Exploratory data analysis (EDA)**: univariate and bivariate analysis of education, continent, job experience, region, prevailing wage, and unit of wage against the case status.
4. **Preprocessing**: target encoded as 1 (Certified) and 0 (Denied), one-hot encoding of categorical variables (21 features), and a stratified split into training (17,836 cases, 70%), validation (6,879 cases, 27%), and test (765 cases, 3%).
5. **Evaluation criterion**: **precision** on the Certified class is the scorer used for cross-validation and tuning. The model is meant to shortlist applications that are likely to be certified, so the priority is that the cases it flags are in fact certified.
6. **Model comparison**: six classifiers (Bagging, Random Forest, Gradient Boosting, AdaBoost, XGBoost, and a single Decision Tree) trained on three versions of the training data: original, oversampled with SMOTE, and randomly undersampled. Each one is scored with stratified 5-fold cross-validation and on the validation set.
7. **Hyperparameter tuning**: `RandomizedSearchCV` (50 iterations, 5-fold) on AdaBoost, Random Forest, and Gradient Boosting.
8. **Final selection** on validation performance and a single evaluation on the test set.

## Exploratory analysis findings

- **Education is the clearest driver.** The certification rate rises with every education level:

  | Education | Applications | Certified |
  |---|---|---|
  | Doctorate | 2,192 | 87.2% |
  | Master's | 9,634 | 78.6% |
  | Bachelor's | 10,234 | 62.2% |
  | High School | 3,420 | 34.0% |

- **Job experience helps.** Applicants with prior experience are certified 74.5% of the time, compared with 56.1% for those without it.
- **Yearly wages are certified far more often than hourly wages.** Cases with a yearly prevailing wage are certified 69.9% of the time, while hourly cases are certified only 34.6% of the time.
- **Certification varies by continent.** Europe has the highest rate (79.2%) and South America the lowest (57.9%). Asia accounts for two thirds of all applications, with a rate of 65.3%.

  | Continent | Applications | Certified |
  |---|---|---|
  | Europe | 3,732 | 79.2% |
  | Africa | 551 | 72.1% |
  | Asia | 16,861 | 65.3% |
  | Oceania | 192 | 63.5% |
  | North America | 3,292 | 61.9% |
  | South America | 852 | 57.9% |

- **Prevailing wage differs by region.** The Midwest and Island regions show higher median wages than the West, Northeast, and South. Certified cases have a slightly higher median wage than denied ones.
- **Numeric variables are independent.** Number of employees, year of establishment, and prevailing wage show no correlation with each other (0.02 or less in absolute value).

## Model comparison

Validation precision of each algorithm with default hyperparameters, by training data version:

| Model | Original data | Oversampled (SMOTE) | Undersampled |
|---|---|---|---|
| Bagging | 0.771 | 0.773 | 0.806 |
| Random Forest | 0.768 | 0.773 | 0.812 |
| Gradient Boosting | 0.771 | 0.776 | 0.822 |
| AdaBoost | 0.758 | 0.759 | 0.810 |
| XGBoost | 0.770 | 0.770 | 0.810 |
| Decision Tree | 0.754 | 0.753 | 0.760 |

The ensemble methods clearly beat the single decision tree, and the models trained on undersampled data reach the highest validation precision. Recall was not measured at this stage.

## Hyperparameter tuning

Three models were tuned with `RandomizedSearchCV`, using precision as the scorer:

| Model | Best hyperparameters |
|---|---|
| AdaBoost (oversampled data) | `n_estimators=100`, `learning_rate=1.0`, base tree with `max_depth=3` |
| Random Forest (search on undersampled data) | `n_estimators=100`, `min_samples_leaf=5`, `max_features=0.3`, `max_samples=1.0` |
| Gradient Boosting (oversampled data) | `n_estimators=175`, `learning_rate=0.1`, `subsample=0.9`, `max_features=0.5` |

Performance of the tuned models on the validation set:

| Model | Accuracy | Recall | Precision | F1 |
|---|---|---|---|---|
| Gradient Boosting | 0.735 | 0.846 | 0.777 | 0.810 |
| AdaBoost | 0.725 | 0.823 | 0.778 | 0.800 |
| **Random Forest (selected)** | **0.737** | **0.847** | **0.779** | **0.812** |

The three tuned models are practically tied. Random Forest was selected because it has the highest validation precision, recall, and F1 by a small margin.

## Final model

**Tuned Random Forest**, evaluated once on the held-out test set (765 applications, 511 of them certified):

| Accuracy | Recall | Precision | F1 |
|---|---|---|---|
| 0.757 | 0.867 | 0.790 | 0.826 |

- **Precision of 0.79**: of the 561 applications the model flags as likely to be certified, 443 are certified. For reference, the base certification rate is 66.8%.
- **Recall of 0.87**: the model finds 443 of the 511 applications that end up certified.
- **Denied cases**: it correctly identifies 136 of the 254 denied applications (54%).

**Most important features**

Approximate importance in the final model, grouping the one-hot encoded columns by original variable:

| Variable | Importance |
|---|---|
| Education of the employee (mainly the High School indicator, about 0.22) | about 0.26 |
| Region of employment | about 0.23 |
| Prevailing wage | about 0.14 |
| Continent | about 0.13 |
| Number of employees | about 0.09 |
| Year of establishment | about 0.07 |
| Job experience | about 0.04 |

Whether the position is full-time and whether the employee requires job training carry almost no weight.

## Applicant profile

Based on the EDA and on the feature importance of the final model:

**More likely to be certified**

- Master's degree or Doctorate.
- Prior job experience.
- Prevailing wage expressed per year.
- Applicants from Europe show the highest certification rate.

**More likely to be denied**

- High School as the highest education level. This is the single strongest signal in the model, with only 34% of these cases certified.
- No prior job experience.
- Prevailing wage expressed per hour.

## How to run the project

**Option 1: Google Colab**

1. Open the notebook with the "Open in Colab" button at the top of this README.
2. Upload `EasyVisa.csv` to your Google Drive.
3. Update the path in the cell that loads the data so it points to your file:

```python
visa = pd.read_csv('/content/drive/MyDrive/PythonCourse/EasyVisa.csv')
```

4. Run the installation cell, restart the runtime, and run the remaining cells in order.

**Option 2: local environment**

```bash
git clone https://github.com/jaimeal931/Easy_Visa_Project.git
cd Easy_Visa_Project
pip install numpy==1.25.2 pandas==1.5.3 scikit-learn==1.5.2 matplotlib==3.7.1 seaborn==0.13.1 xgboost==2.0.3 imbalanced-learn jupyter
jupyter notebook EasyVisa_Project_Notebook.ipynb
```

When running locally, remove the cell that mounts Google Drive and change the `pd.read_csv` path to the location of your copy of `EasyVisa.csv`.

Each hyperparameter search takes roughly 9 to 10 minutes on Colab.

## Limitations and next steps

- **The final Random Forest mixes two resampling strategies.** Its hyperparameters were searched on undersampled data, but the final fit was done on the SMOTE-oversampled training set. The next step is to tune and fit on the same version of the data.
- **Resampling was applied before cross-validation.** Cross-validation scores on resampled data are therefore not directly comparable with validation scores. Moving SMOTE and undersampling inside an `imblearn` pipeline would fix this.
- **The test set is small** (765 cases, 3% of the data), so the test metrics carry more uncertainty than a larger hold-out would.
- **The tuned models are practically tied**, and the gain over the default models in validation precision is small. The default models trained on undersampled data scored higher validation precision (0.81 to 0.82) than the tuned ones, although their recall was not measured, so that route deserves a full evaluation.
- **Prevailing wage is not normalized.** Hourly, weekly, monthly, and yearly wages share one column. Converting everything to an annual wage would make the variable comparable across cases.
- **XGBoost was compared with default settings only.** Its tuning step is included in the notebook but was not run.

## Tech stack

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, imbalanced-learn, XGBoost, and Google Colab.

## Author

**Jaime Anguiano Leal** ([@jaimeal931](https://github.com/jaimeal931))
