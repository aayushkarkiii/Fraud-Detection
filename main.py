from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import time
from datetime import datetime

from core.parser import parse_transaction_file, detect_column_types
from core.preprocessor import preprocess_features
from core.anamoly_detector import detect_frauds, get_fraud_summary

app = FastAPI(
    title="Fraud Detection System",
    description="Detect fraudulent transactions using Machine Learning (Isolation Forest)",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_FOLDER = "uploads/"
STATIC_FOLDER = "static"
FRAUD_OUTPUT = "frauds_detected.csv"

# Create directories if they don't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)

# Mount static files directory
app.mount("/static", StaticFiles(directory=STATIC_FOLDER), name="static")

# Setup templates
templates = Jinja2Templates(directory="templates")


def generate_fraud_charts(df_anomalies):
    """Generate fraud visualization charts."""
    charts = []
    
    # Chart 1: Risk Level Distribution (Pie Chart)
    plt.figure(figsize=(10, 8))
    
    risk_counts = df_anomalies['risk_level'].value_counts()
    colors = {'High': '#ff4b2b', 'Medium': '#ffd200', 'Low': '#38ef7d'}
    pie_colors = [colors.get(r, '#888') for r in risk_counts.index]
    
    wedges, texts, autotexts = plt.pie(
        risk_counts.values, 
        labels=risk_counts.index,
        autopct='%1.1f%%',
        colors=pie_colors,
        explode=[0.05 if r == 'High' else 0 for r in risk_counts.index],
        shadow=True
    )
    plt.setp(autotexts, size=12, weight="bold", color="black")
    plt.setp(texts, size=14)
    plt.title('Transaction Risk Distribution', fontsize=16, fontweight='bold')
    
    risk_chart_path = os.path.join(STATIC_FOLDER, "risk_distribution.png")
    plt.savefig(risk_chart_path, dpi=150, bbox_inches='tight')
    plt.close()
    charts.append(("risk_distribution.png", risk_chart_path))
    
    # Chart 2: Fraud Probability Distribution (Histogram)
    plt.figure(figsize=(12, 6))
    
    plt.hist(df_anomalies['fraud_probability'], bins=50, edgecolor='black', alpha=0.7)
    plt.axvline(x=0.7, color='red', linestyle='--', linewidth=2, label='High Risk Threshold (0.7)')
    plt.axvline(x=0.4, color='orange', linestyle='--', linewidth=2, label='Medium Risk Threshold (0.4)')
    plt.xlabel('Fraud Probability', fontsize=12)
    plt.ylabel('Number of Transactions', fontsize=12)
    plt.title('Fraud Probability Distribution', fontsize=16, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    prob_chart_path = os.path.join(STATIC_FOLDER, "fraud_probability.png")
    plt.savefig(prob_chart_path, dpi=150, bbox_inches='tight')
    plt.close()
    charts.append(("fraud_probability.png", prob_chart_path))
    
    return charts


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """Serve the main page."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/analyze")
async def analyze_transactions(file: UploadFile = File(...)):
    """
    Analyze a transaction file for potential frauds.
    
    - **file**: CSV file with transaction data
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file selected!")
    
    file_ext = file.filename.split('.')[-1].lower()
    if file_ext not in ['csv', 'txt']:
        raise HTTPException(status_code=400, detail="Only .csv files are supported!")
    
    try:
        # Start timing
        start_time = time.time()
        
        # Save uploaded file
        file_path = os.path.join(UPLOAD_FOLDER, file.filename)
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        # Parse → preprocess → detect frauds
        df_parsed = parse_transaction_file(file_path)
        
        # Detect column types for feature extraction
        column_info = detect_column_types(df_parsed)
        
        df_features = preprocess_features(df_parsed, column_info)
        
        # Adjust contamination based on expected fraud rate
        # Default 5% contamination
        contamination = 0.05
        df_results = detect_frauds(df_features, contamination=contamination)
        
        # Add original data back
        for col in df_parsed.columns:
            if not col.startswith('_') and col not in df_results.columns:
                df_results[col] = df_parsed[col].values
        
        # Get summary
        summary = get_fraud_summary(df_results)
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Generate charts
        charts = generate_fraud_charts(df_results)
        
        # Filter to show only suspicious transactions (Medium + High risk)
        df_suspicious = df_results[df_results['risk_level'].isin(['High', 'Medium'])]
        
        # Select columns for display
        display_cols = ['fraud_probability', 'risk_level']
        
        # Add original data columns (first 5)
        for col in df_parsed.columns[:5]:
            if col not in display_cols:
                display_cols.append(col)
        
        # Save filtered results
        output_cols = [col for col in display_cols if col in df_suspicious.columns]
        df_suspicious[output_cols].to_csv(FRAUD_OUTPUT, index=False)
        
        # Build response
        response_data = {
            "summary": summary,
            "chart_url": charts[0][0] if charts else None,
            "risk_chart_url": charts[1][0] if len(charts) > 1 else None
        }
        
        if df_suspicious.empty:
            response_data["message"] = "✅ No suspicious transactions detected!"
        else:
            high_risk = len(df_results[df_results['risk_level'] == 'High'])
            response_data["message"] = f"🚨 Found {high_risk} high-risk transactions out of {summary['total_transactions']} total transactions!"
            response_data["anomalies_html"] = df_suspicious[output_cols].to_html(classes="table table-striped table-hover")
        
        return JSONResponse(content=response_data)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")


@app.get("/download")
async def download_frauds():
    """Download the detected frauds CSV file."""
    if os.path.exists(FRAUD_OUTPUT):
        return FileResponse(
            FRAUD_OUTPUT,
            media_type="text/csv",
            filename="detected_frauds.csv"
        )
    raise HTTPException(status_code=404, detail="No fraud results found!")


# ==================== Startup Event ====================

@app.on_event("startup")
async def startup_event():
    """Initialize app on startup."""
    print("🚀 Starting Fraud Detection System...")
    print("✅ System ready - MongoDB logging disabled")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)

