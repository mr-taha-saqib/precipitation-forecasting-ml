# Precipitation Forecasting with Machine Learning

A comprehensive multi-model comparative study for precipitation forecasting using the LamaH-CE hydrological dataset. This project implements and compares four different modeling approaches: time series (ARIMA), regression (Linear Regression), ensemble (Random Forest), and deep learning (DNN) for 1-7 day ahead precipitation predictions.

## Project Overview

This project addresses the challenge of accurate precipitation forecasting using machine learning techniques. It leverages meteorological features from the LamaH-CE dataset to predict daily precipitation across multiple forecast horizons.

### Key Features

- **Multi-Model Comparison**: Implements 4 different modeling approaches
- **Multi-Horizon Forecasting**: Predictions for 1, 3, and 7 days ahead
- **Comprehensive Feature Analysis**: 20 meteorological features including temperature, humidity, radiation, and wind
- **Hyperparameter Optimization**: Systematic tuning of best-performing models
- **Feature Importance Analysis**: Identifies key predictors for precipitation

## Dataset

**LamaH-CE (Large-Sample Data for Hydrology and Environmental Sciences for Central Europe)**

- 100 randomly selected catchments from 859 total basins
- Daily time series from 1981-2019 (39 years)
- 1,424,400 total observations
- No missing values

### Features Used

| Category | Features |
|----------|----------|
| **Temperature** | 2m temperature (max, mean, min), 2m dew point temperature (max, mean, min) |
| **Wind** | 10m wind components (u, v) |
| **Radiation** | Surface net solar radiation, surface net thermal radiation |
| **Vegetation** | Forecast albedo, leaf area index (high/low vegetation) |
| **Hydrology** | Snow water equivalent, volumetric soil water (layers 1-3, 4) |
| **Pressure** | Surface pressure |
| **Evapotranspiration** | Total evapotranspiration |

## Models Implemented

### 1. Naive Baseline (t-1 Persistence)
- **Description**: Predicts tomorrow's precipitation equals today's precipitation
- **Performance**: MAE: 3.565, RMSE: 6.293
- **Purpose**: Baseline comparison for all ML models

### 2. ARIMA (Time Series Model)
- **Description**: Auto-regressive Integrated Moving Average
- **Order**: (1, 0, 3) with intercept
- **Performance**: MAE: 2.913, RMSE: 4.021
- **Approach**: Univariate time series on aggregated daily precipitation

### 3. Linear Regression (Regression Model)
- **Description**: Standard linear regression with standardized features
- **Performance**: MAE: 3.515, RMSE: 5.175
- **Approach**: Multivariate regression using all 20 meteorological features

### 4. Random Forest (Ensemble/Nonlinear Model)
- **Description**: Ensemble of decision trees
- **Performance (Before Tuning)**: MAE: 3.334, RMSE: 4.982
- **Performance (After Tuning)**: MAE: 3.266, RMSE: 4.941
- **Hyperparameters**: 300 estimators, max_depth=15, min_samples_split=5
- **Approach**: Non-linear ensemble learning

### 5. Deep Neural Network (DNN)
- **Architecture**:
  - Input Layer: 20 features
  - Hidden Layer 1: 128 neurons (ReLU) + Dropout(0.2)
  - Hidden Layer 2: 64 neurons (ReLU) + Dropout(0.2)
  - Hidden Layer 3: 32 neurons (ReLU)
  - Output Layer: 1 neuron (linear)
- **Performance**: MAE: 3.268, RMSE: 5.000
- **Training**: 20 epochs, batch_size=256, Adam optimizer

## Results

### 1-Day Ahead Forecasting

| Model | Model Type | MAE | RMSE |
|-------|-----------|-----|------|
| Naive (t-1) Baseline | Baseline | 3.565 | 6.293 |
| ARIMA | Time Series | 2.913 | 4.021 |
| Linear Regression | Regression | 3.515 | 5.175 |
| Random Forest | Ensemble/Nonlinear | 3.334 | 4.982 |
| DNN | Neural Network | 3.268 | 5.000 |

### Multi-Horizon Forecasting (Optimized Random Forest)

| Forecast Horizon | MAE | RMSE |
|-----------------|-----|------|
| 1 Day | 3.266 | 4.941 |
| 3 Days | 3.807 | 5.685 |
| 7 Days | 3.957 | 5.839 |

### Feature Importance (Top 5 by Random Forest)

1. Surface net thermal radiation (mean) - 8.29%
2. Surface pressure - 8.07%
3. Total evapotranspiration - 6.82%
4. 10m wind (v-component) - 6.72%
5. Surface net solar radiation (max) - 5.95%

## Installation

### Requirements

```bash
pip install numpy pandas scikit-learn tensorflow matplotlib seaborn pmdarima
```

### Python Version
- Python 3.8+

### Dependencies
```
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
tensorflow>=2.8.0
matplotlib>=3.4.0
seaborn>=0.11.0
pmdarima>=2.0.0
```

## Usage

### Running the Notebook

1. Clone the repository:
```bash
git clone https://github.com/mr-taha-saqib/precipitation-forecasting-ml.git
cd precipitation-forecasting-ml
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download the LamaH-CE dataset from [official source](https://zenodo.org/record/4525244)

4. Open and run the Jupyter notebook:
```bash
jupyter notebook Precipitation_Forecasting.ipynb
```

### Data Loading Options

The notebook supports two data loading methods:

**Option 1**: Upload .tar.gz directly in Google Colab
```python
files.upload()  # Upload LamaH-CE_daily.tar.gz
```

**Option 2** (Faster): Upload to Google Drive first
```python
drive.mount('/content/drive')
tar_path = "/content/drive/My Drive/LamaH-CE_daily.tar.gz"
```

## Project Structure

```
precipitation-forecasting-ml/
├── Precipitation_Forecasting.ipynb    # Main analysis notebook
├── README.md                          # Project documentation
├── requirements.txt                   # Python dependencies
├── model_rmse_comparison.png          # Model comparison visualization
├── feature_importance_rf.png          # Feature importance plot
├── multi_horizon_performance.png      # Multi-horizon results
└── rf_before_after_tuning.png        # Hyperparameter tuning results
```

## Key Findings

1. **Best Overall Performance**: ARIMA achieved the lowest RMSE (4.021) for 1-day ahead forecasting on aggregated time series, while Random Forest performed best among multivariate models.

2. **Feature-Based Models**: All machine learning models utilizing meteorological features significantly outperformed the naive baseline.

3. **Important Predictors**: Thermal radiation, surface pressure, evapotranspiration, and wind patterns emerged as the most influential features.

4. **Forecast Horizon Impact**: Prediction accuracy degrades with increasing forecast horizon, with RMSE increasing from 4.941 (1-day) to 5.839 (7-day).

5. **Hyperparameter Tuning**: Optimizing Random Forest parameters improved RMSE by 0.041, demonstrating the value of systematic tuning.

## Methodology

### Data Preprocessing
- Train/Validation/Test Split: 70/15/15
- Feature Standardization: StandardScaler for linear models and DNN
- No missing values in the dataset
- Target variable shifted by -h days for h-day ahead forecasting

### Model Evaluation
- Metrics: Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE)
- Cross-validation on validation set
- Final evaluation on held-out test set

### Hyperparameter Optimization
- Grid search approach for Random Forest
- Validation set used for hyperparameter selection
- Parameters tuned: n_estimators, max_depth, min_samples_split, min_samples_leaf

## Future Improvements

- [ ] Implement LSTM/GRU for temporal sequence modeling
- [ ] Add spatial features (catchment characteristics)
- [ ] Ensemble model combining multiple approaches
- [ ] Investigate extreme precipitation events separately
- [ ] Add probabilistic forecasting (prediction intervals)
- [ ] Implement real-time forecasting pipeline

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this code or methodology in your research, please cite:

```bibtex
@software{precipitation_forecasting_ml,
  author = {Taha Saqib},
  title = {Precipitation Forecasting with Machine Learning: A Multi-Model Comparative Study},
  year = {2025},
  url = {https://github.com/mr-taha-saqib/precipitation-forecasting-ml}
}
```

## Acknowledgments

- LamaH-CE dataset creators and contributors
- Scikit-learn, TensorFlow, and pmdarima development teams

## Contact

For questions or collaboration opportunities, please open an issue on GitHub.

---

**Note**: This project was developed for educational and research purposes to demonstrate various machine learning approaches to precipitation forecasting.