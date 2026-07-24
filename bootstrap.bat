@echo off
title Twitter Sentiment Analysis - Project Setup

echo ==========================================
echo Twitter Sentiment Analysis Setup
echo ==========================================
echo.

:: Create Virtual Environment
echo [1/6] Creating Virtual Environment...
python -m venv venv

:: Activate Virtual Environment
call venv\Scripts\activate

:: Upgrade pip
echo.
echo [2/6] Upgrading pip...
python -m pip install --upgrade pip

:: Install Libraries
echo.
echo [3/6] Installing Libraries...
pip install pandas numpy matplotlib seaborn plotly scikit-learn nltk spacy streamlit wordcloud joblib jupyter notebook

:: Download SpaCy Model
echo.
echo [4/6] Downloading SpaCy English Model...
python -m spacy download en_core_web_sm

:: Generate requirements.txt
echo.
echo [5/6] Creating requirements.txt...
pip freeze > requirements.txt

:: Create VS Code settings folder
mkdir .vscode 2>nul

echo.
echo [6/6] Setup Complete!

echo.
echo ==========================================
echo PROJECT IS READY
echo ==========================================
echo.

pause