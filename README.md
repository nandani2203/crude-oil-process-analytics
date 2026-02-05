# Crude Oil Process Analytics & Yield Prediction

This project applies data science, machine learning, and process modeling techniques to analyze crude oil refining operations. It integrates predictive analytics, multivariate fault detection, and hydrocracking kinetics simulation to derive operational and process insights.

---

## Project Objectives

- Predict crude oil distillation yield using process parameters
- Detect abnormal refinery operating conditions
- Model hydrocracking reaction kinetics
- Analyze fast and slow reaction dynamics

---

## Modules

### Yield Prediction Modeling
- Built a regression model to predict percentage yield
- Used API gravity, vapour pressure, and distillation temperatures
- Achieved **R² ≈ 0.88** for yield prediction

**Tech:** Python, Pandas, Scikit-learn

---

### Fault Detection & Process Monitoring
- Implemented PCA-based multivariate analysis
- Applied **Hotelling’s T²** and **Q statistics**
- Identified deviations from normal plant operations

**Tech:** PCA, Statistical Monitoring, NumPy

---

### Hydrocracking Kinetics Modeling
- Modeled reaction kinetics using ODE systems
- Applied **Singular Value Decomposition (SVD)**
- Identified fast and slow time-scale dynamics
- Generated concentration profiles and phase portraits

**Tech:** SciPy, Numerical Simulation

---

## Sample Outputs

### Yield Prediction
![Yield Plot](results/plots/yield_prediction_plot.png)

### Fault Detection Monitoring
![T2 Plot](results/plots/T2_statistic_plot.png)  
![Q Plot](results/plots/Q_statistic_plot.png)

### Reaction Kinetics Simulation
![Concentration](results/plots/concentration_vs_time.png)  
![Phase Portrait](results/plots/phase_portrait.png)

---

## Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn
- SciPy
- PCA & Statistical Modeling

---


