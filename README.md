# SAP Gen AI Chat Agent - Setup Guide

## Quick Start

### 1. Install Python (if not installed)
Download from: https://www.python.org/downloads/
- Check "Add Python to PATH" during installation

### 2. Copy Your Sales Data
Copy `Data Dump 2.csv` from Downloads to:
```
C:\Users\b.kahihu.TROLLEY\.gemini\antigravity\scratch\sap-genai-agent\data\
```

### 3. Create Virtual Environment & Install Dependencies
Open PowerShell in the project folder and run:
```powershell
cd C:\Users\b.kahihu.TROLLEY\.gemini\antigravity\scratch\sap-genai-agent

# Create virtual environment
python -m venv venv

# Activate it
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 4. Run the App
```powershell
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

---

## Project Structure
```
sap-genai-agent/
├── .env                 ✅ SAP credentials configured
├── requirements.txt     ✅ Dependencies listed
├── app.py              ✅ Streamlit UI with chat + Top 20 viz
├── agent/
│   ├── sap_client.py   ✅ GPT-5 connection
│   └── tools.py        ✅ Data analysis tools
├── utils/
│   └── data_loader.py  ✅ CSV loading with caching
└── data/               ✅ Place your CSV here
```

## Features
- 💬 Chat with AI about your sales data
- 📈 Top 20 items visualization
- 🔍 Data explorer with search
- 🚀 Powered by SAP Gen AI Hub (GPT-5)
