# Smart City Traffic Intelligence: From Data Analytics to AI-Powered Mobility

**NUS School of Computing — AI, ML and Data Science | Week 33 Capstone Project**

## 1. Project overview

This capstone develops an end-to-end traffic intelligence solution to support traffic management and commuter mobility. It progresses from exploratory data analytics to a reproducible Python pipeline, machine learning, travel timing recommendations and a simulated model deployment and monitoring workflow.

## 2. Repository structure

| Directory | Contents |
| --- | --- |
| [part1_dataanalytics](part1_dataanalytics/) | SQL analysis, descriptive statistics, correlation, probability, Power BI dashboard and insights report |
| [part2_python](part2_python/) | Data cleaning, feature engineering, visualisations, command-line application, logging and methodology report |
| [part3_machinelearning](part3_machinelearning/) | Machine learning notebooks, evaluation results, explainability, MLflow, recommendation system, MLOps and responsible AI reports |

The three parts form a connected workflow: raw data → analysis → cleaned and engineered data → model training and evaluation → recommendations → deployment simulation and monitoring.

## 3. Dataset

The course-provided Metro Interstate Traffic Volume dataset contains 48,204 records of westbound I-94 traffic near Minneapolis–St Paul, covering 2012–2018. Variables include hourly traffic volume, timestamp, holiday, temperature (Kelvin), rainfall, snowfall, cloud cover and weather categories.

Dataset reference: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume).

The cleaned dataset contains 48,187 records and 40,575 distinct timestamps. Multiple weather observations can share a timestamp; record counts are therefore not necessarily counts of unique hours.

## 4. Tools and technologies

| Part | Tools |
| --- | --- |
| 1 | SQLite, DB Browser for SQLite, Google Colab, Pandas, NumPy, Power BI Desktop |
| 2 | Python, Anaconda Spyder, Pandas, NumPy, Matplotlib, Python logging |
| 3 | Google Colab, Scikit-learn, mlxtend, TensorFlow/Keras, SHAP, MLflow, FastAPI, SciPy, Joblib, ipywidgets |
| All | Git and GitHub for version control |

## 5. Getting started

Clone the repository or download it using GitHub's Code → Download ZIP option.

```bash
git clone https://github.com/eightdays9898/smart-city-traffic-capstone.git
cd smart-city-traffic-capstone
```

Use the original course dataset if an input CSV is not included. Follow the input filenames and paths in each script or notebook. Use the supplied dependency files where available; otherwise install the packages listed in the relevant section below.

### Part 1 — Data analytics

1. Import the original CSV into SQLite as `traffic_data` using DB Browser for SQLite.
2. Run the SQL queries for annual traffic trends and year-on-year changes.
3. Open the statistics and probability notebooks in Colab, upload the requested CSV and execute cells in order.
4. Open the Power BI dashboard in Power BI Desktop. If necessary, update the data source path and refresh the data.
5. Refer to the Part 1 insights report for interpretations.

### Part 2 — Python pipeline

Open Anaconda Prompt and navigate to `part2_python`. Install the dependencies using the local requirements file if provided, or run:

```bash
pip install pandas numpy matplotlib
```

Place the raw CSV at the input path specified in the pipeline (the developed workflow uses `data/raw_traffic.csv`). Execute the main scripts in this order, from their containing directory:

```bash
python pipeline.py
python feature_engineering.py
python visualizations.py
python traffic_app.py
```

Alternatively, open each script in Spyder and press F5 in the same order. The pipeline produces cleaned data, engineered features and saved figures. Run the accompanying verification scripts where provided.

To display figures interactively, use `python visualizations.py --show`.

#### Running the mini-application

Launch `traffic_app.py` and follow the menu prompts:

| Command | Function |
| --- | --- |
| 1 | Query traffic by date and hour |
| 2 | Identify high-traffic periods using a specified threshold |
| 3 | Compare weekday and weekend traffic |
| 4 | Recommend historically lower-traffic travel windows |
| 5 | Analyse traffic by weather condition |
| 0 | Exit |

Example: select command 4, enter `weekday`, departure hours `8` and `18`, and optionally enter `Clear` as the weather condition. Invalid inputs are handled without terminating the interactive session.

### Part 3 — Machine learning and AI

Open the notebooks in Google Colab and run their cells sequentially. Google Drive mounting is not required. Upload individual requested files from earlier task outputs and download generated output archives before the runtime resets. A CPU runtime is sufficient for most tasks; a GPU is optional for LSTM training.

| Stage | Method | Required inputs / dependencies |
| --- | --- | --- |
| Preparation | Quartile congestion categories and proxy accident-risk labels | Part 2 featured data |
| Task 1 | Logistic Regression, Random Forest Classifier, Linear Regression and Random Forest Regressor; dummy baselines | Original raw CSV; produces train, validation and test CSVs, models and predictions |
| Task 2 | K-means, PCA and Apriori association rules | Task 1 train, validation and test CSVs |
| Task 3 | LSTM and comparable lag-based Random Forest; SHAP | Task 1 train, validation and test CSVs |
| Task 4 | MLflow tracking of three Random Forest configurations | Task 1 train, validation and test CSVs |
| Task 5 | Interactive model-based travel timing recommendations | Task 1 `train.csv`; Task 4 `task4_best_regressor.joblib` |
| Task 6 | Model versioning, FastAPI, monitoring and alerts | Task 1 train, validation and test CSVs; Task 4 selected model and `experiments.csv` |
| Task 7 | Bias, fairness, governance and sustainability | Task 1 `train.csv`, `test.csv`, `test_predictions.csv`; Task 4 `experiments.csv`; supporting findings from other tasks |

Follow the installation cells in the notebooks for additional dependencies. Task 1 recorded Python 3.13.18, Scikit-learn 1.6.1, Pandas 2.2.3 and NumPy 2.4.6. Use compatible versions when loading saved models, and only load trusted Joblib artifacts.

The FastAPI deployment is tested locally using `TestClient`, with `GET /health` and `POST /predict`. No public server is required. The prediction endpoint returns estimated traffic volume and the model release identifier.

## 6. Methodology and key findings

- **Part 1:** Annual traffic totals are affected by uneven observation coverage. Temperature has limited linear explanatory power for traffic volume; association does not establish causation.
- **Part 2:** Data validation, duplicate removal, monthly median imputation and time/weather feature engineering support reproducible analysis. The visualisations reveal different weekday and weekend traffic patterns. Temperature is retained in Kelvin.
- **Part 3:** Chronological splitting by unique timestamp, training-only preprocessing and exclusion of target-derived predictors reduce leakage. K-means identifies seven traffic-condition clusters, while Apriori identifies congestion-related associations. LSTM and lag-based Random Forest models forecast next-hour traffic. MLflow tracks model configurations and performance, and the selected model supports historical scenario-based travel recommendations.

### Selected model results

| Experiment | Metric | Result |
| --- | --- | ---: |
| Task 1 Random Forest Classifier | Test accuracy | 97.82% |
| Task 1 Random Forest Classifier | Test F1 | 0.9163 |
| Task 1 Random Forest Regressor | Test MAE | 269.9 vehicles |
| Task 3 LSTM | Next-hour test MAE | 203.20 vehicles |
| Task 3 lag-based Random Forest | Next-hour test MAE | 157.90 vehicles |
| Task 4 lightweight Random Forest | Validation MAE | 274.65 vehicles |
| Task 4 lightweight Random Forest | Test MAE | 284.27 vehicles |

Task 3 uses recent traffic observations and a different forecasting evaluation sample, so its results should not be directly ranked against Task 1 contextual predictions. The Task 4 lightweight model was selected using validation MAE, not test performance. It required approximately 82% less training time than the largest tested configuration.

The Task 7 assessment identified higher Task 1 regression errors during fog, snow, weekends and peak periods. The Task 6 monitoring simulation successfully demonstrated both normal and alert scenarios. See the final capstone report and standalone responsible AI reports for detailed findings.

## 7. Logging configuration

Python's built-in `logging` module records processing milestones, data quality issues, model training, saved outputs and errors. The default level is INFO. Part 2 uses console and append-mode `pipeline.log` output; Part 3 notebooks create task-specific log files in their configured output folders and include them in downloadable archives.

| Level | Purpose |
| --- | --- |
| DEBUG | Intermediate calculations and troubleshooting |
| INFO | Successful processing stages, model training, figure saves and application commands with arguments |
| WARNING | Recoverable data issues, insufficient coverage and monitoring alerts |
| ERROR | Invalid inputs or processing failures |

Where supported, enable detailed logging using `--debug`, for example `python pipeline.py --debug`. User-facing CLI menus and query results use print statements; internal progress uses logging. Notebook warning filters target the recurring `utcnow()` deprecation warning rather than suppressing all warnings.

## 8. Assumptions and limitations

- The dataset covers one highway corridor and has uneven temporal and weather representation.
- Traffic volume is not a direct measure of congestion, speed or journey duration.
- No actual accident dataset is available. The binary high-risk label is a proxy defined by High/Severe traffic and severe or low-visibility weather. It does not measure actual accident probability or guarantee safety.
- Training-derived congestion quartiles are 1,160, 3,331 and 4,924 vehicles. These are distinct from the fixed 5,500-vehicle threshold used in Part 1.
- Historical associations and SHAP explanations do not establish causation. SHAP explains the comparable Random Forest, not the LSTM itself.
- Travel recommendations concern timing, not alternative routes or real-time traffic forecasts.
- Deployment and monitoring are simulations. Alert thresholds are illustrative and require human review before operational use.
- Training duration is an indicator of computational cost, not a direct measure of energy use or carbon emissions. Demographic fairness cannot be assessed without demographic data.

## 9. Reproducibility and submission

The repository uses incremental Git commits to document development. Review the notebooks, scripts, saved results, figures, logs and reports within each part. To reproduce results, run the tasks in the sequence described above and retain the generated files for downstream tasks. A fixed random seed of 42 is used in the main modelling experiments; numerical results and training times may vary with software versions and hardware.

The project is an educational capstone and historical decision-support prototype, not a production traffic-control or road-safety system.


