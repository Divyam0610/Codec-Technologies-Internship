from pathlib import Path

print("="*50)
print("Twitter Sentiment Analysis Project Setup")
print("="*50)

folders = [
    "assets",
    "assets/images",
    "assets/icons",
    "data",
    "data/raw",
    "data/processed",
    "models",
    "notebooks",
    "reports",
    "src",
    "streamlit",
    ".vscode"
]

files = {
    "README.md": "# Twitter Sentiment Analysis\n",
    "requirements.txt": "",
    ".gitignore": """venv/
__pycache__/
*.pyc
.ipynb_checkpoints/
models/*.pkl
.env
""",
    "app.py": "",
    "setup.py": "",
    "src/__init__.py": "",
    "src/preprocessing.py": "",
    "src/train.py": "",
    "src/predict.py": "",
    "src/visualization.py": "",
    "src/utils.py": "",
    "notebooks/EDA.ipynb": "",
}

for folder in folders:
    Path(folder).mkdir(parents=True, exist_ok=True)

for file, content in files.items():
    path = Path(file)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(content, encoding="utf-8")

print("\nProject Structure Created Successfully!\n")

print("""
Twitter-Sentiment-Analysis/
│
├── assets/
│   ├── images/
│   └── icons/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
├── notebooks/
├── reports/
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── predict.py
│   ├── visualization.py
│   ├── utils.py
│   └── __init__.py
│
├── streamlit/
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
└── setup.py
""")

print("Next Step:")
print("1. Create Virtual Environment")
print("2. Install Libraries")
print("3. Download Dataset")