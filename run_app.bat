@echo off
REM Double-click launcher for the SHM-DT interface
cd /d "%~dp0"
pip show streamlit >nul 2>&1 || pip install rdflib pandas scikit-learn scipy opencv-python-headless streamlit joblib
streamlit run shm/app.py
pause
