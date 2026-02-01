# 🚨 Fraud Detection System

A Python + FastAPI web application that detects potentially fraudulent transactions using Machine Learning (Isolation Forest) and visualizes the results for easy analysis.

## 🚀 Features

- **Upload Transaction Data** - Support for CSV files with various transaction formats
- **Smart Auto-Detection** - Automatically identifies columns like amount, merchant, location, etc.
- **Fraud Probability Scoring** - Each transaction gets a fraud probability score (0-1)
- **Risk Level Classification** - Categorizes transactions as Low/Medium/High risk
- **Visual Analytics** - Pie charts showing risk distribution and probability histograms
- **CSV Export** - Download detected suspicious transactions for further analysis

## 🧰 Tech Stack

- **Python 3.10+** - Core programming language
- **FastAPI** - Modern web framework for building APIs
- **scikit-learn** - Isolation Forest ML algorithm for anomaly/fraud detection
- **pandas** - Data manipulation and CSV handling
- **matplotlib** - Visualization and charts
- **numpy** - Numerical computations

## 🏃‍♂️ Quick Start

1. Clone the repository (or navigate to the project folder)
   ```bash
   cd /media/aayush/Aayush\ File/log_analyser
   ```

2. Create & activate virtual environment (optional but recommended)
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

4. Run the application
   ```bash
   python main.py
   ```

5. Open http://127.0.0.1:8000/ in your browser

## 📂 Supported Data Formats

The system automatically detects common transaction columns:

| Column Type | Keywords |
|-------------|----------|
| **Amount** | amount, price, cost, value, total, debit, credit |
| **User ID** | user_id, customer_id, account, cardholder |
| **Merchant** | merchant, vendor, store, category |
| **Location** | location, city, country, address |
| **Date/Time** | date, time, timestamp, created_at |

### Example CSV Format:
```csv
amount,merchant,category,location,time,user_id
1500.00,Amazon,Shopping,US,14:30,1001
250.50,Starbucks,Food,Canada,09:15,1002
9999.99,Unknown,Crypto,Nigeria,03:45,1003
```

## 📊 How It Works

1. **Data Parsing**: Read and validate CSV transaction files
2. **Feature Engineering**: Extract fraud-relevant features:
   - Transaction amount (z-score, percentiles, round numbers)
   - Transaction velocity (frequency per user)
   - Time-based patterns (unusual hours, weekends)
   - Merchant risk categories
   - Foreign transaction detection
3. **ML Detection**: Use Isolation Forest to identify anomalies
4. **Risk Classification**: Assign risk levels (Low/Medium/High)
5. **Visualization**: Display charts and detailed results

## 🎯 Risk Levels

| Level | Fraud Probability | Action |
|-------|------------------|--------|
| 🔴 **High** | ≥ 70% | Immediate review required |
| 🟡 **Medium** | 40-69% | Flag for investigation |
| 🟢 **Low** | < 40% | Normal transactions |

## 📁 Project Structure

```
log_analyser/
├── Readme.md                    # This file
├── main.py                      # FastAPI web application
├── requirements.txt             # Python dependencies
├── TODO.md                      # Development tasks
├── core/
│   ├── parser.py               # CSV transaction data parsing
│   ├── preprocessor.py         # Feature engineering for fraud detection
│   └── anamoly_detector.py     # Isolation Forest ML implementation
├── uploads/                    # Uploaded transaction files
└── static/                     # Charts and visualizations
    ├── risk_distribution.png
    └── fraud_probability.png
```

## 💻 Usage

1. Open the web UI at http://127.0.0.1:8000/
2. Click "Choose File" and upload your CSV transaction data
3. Click "Analyze for Frauds"
4. Review:
   - Summary statistics (total transactions, fraud count, risk distribution)
   - Pie chart showing risk breakdown
   - Histogram of fraud probabilities
   - Table of suspicious transactions
5. Click "Download CSV" to export flagged transactions

## 🔧 Command Line Usage

```bash
# Analyze a CSV file directly
python core/anamoly_detector.py transactions.csv

# Parse and preview data
python core/parser.py transactions.csv
```

## 📈 Future Improvements

- [ ] Add support for real-time streaming transaction analysis
- [ ] Implement user behavior profiling
- [ ] Add clustering to group similar fraud patterns
- [ ] Create REST API endpoints for integration
- [ ] Add email/alert notifications for high-risk transactions
- [ ] Implement supervised learning with labeled fraud data
- [ ] Add multi-user support and authentication

## 👤 Author

Made with ❤️ for fraud detection use cases

---

**Note**: This system uses unsupervised learning (Isolation Forest) which works well for detecting unusual patterns. For production deployment, consider combining with rule-based filters and supervised models trained on labeled fraud data.

