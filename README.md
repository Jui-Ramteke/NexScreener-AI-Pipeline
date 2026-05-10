# 🎯 NexScreener AI Pipeline
*An end-to-end NLP pipeline for automated candidate ranking and resume intelligence.*

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32.0-FF4B4B.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine_Learning-F7931E.svg)
![NLP](https://img.shields.io/badge/NLP-TF--IDF-success.svg)

## 📌 Overview
NexScreener AI automates the time-consuming process of resume screening using machine learning. It instantly compares candidate resumes against job descriptions, scoring and ranking them based on exact technical skill matches. Featuring a sleek dark-mode dashboard and detailed analytics, it helps HR teams and technical recruiters identify top talent and critical skill gaps in seconds.

## 📸 System Previews

### 1. Live Leaderboard & Screening Engine
The core engine parses PDF resumes and ranks candidates based on their mathematical match to the Job Description.
![Screening Engine](images/1.png)

### 2. HR Analytics Dashboard
High-level KPIs and interactive charts showing pipeline distribution and candidate statuses.
![Analytics Dashboard](images/2.png)

### 3. Candidate Deep-Dive Profiles
A detailed breakdown of an individual candidate's detected strengths (matched keywords) and critical gaps (missing skills).
![Candidate Profiles](images/3.png)

## 🏗️ Core Architecture (The 8 Modules)
This project is built using a modular, pipeline-based architecture:
1. **Document Ingestion Module:** Secure upload and binary-to-text extraction using `pdfplumber`.
2. **Job Description (JD) Processor:** Cleans and normalizes text to establish the vector "ground truth".
3. **NLP Skill Extraction Engine:** Compares parsed text using Set Intersection to find explicit skill gaps.
4. **Vector Matching Engine:** Utilizes `TfidfVectorizer` and `cosine_similarity` to calculate a 0-100% geometric match score.
5. **Smart Ranking & Status System:** Automatically assigns `Shortlisted`, `Review Later`, or `Rejected` statuses based on dynamic thresholds.
6. **Enterprise Analytics Dashboard:** Renders interactive data visualizations using `Plotly`.
7. **Candidate Deep-Dive Profiles:** Drill-down UI for individual resume gap analysis.
8. **Automated Report Export:** Packages pipeline results into downloadable CSV reports for external HR systems.

## 💻 Tech Stack
* **Language:** Python
* **Machine Learning / NLP:** Scikit-learn (TF-IDF, Cosine Similarity), Regular Expressions (Regex)
* **Data Manipulation:** Pandas, NumPy
* **Data Visualization:** Plotly Express
* **Frontend UI:** Streamlit (Custom Dark Mode CSS)

## 🚀 How to Run Locally

**1. Clone the repository**
```bash
git clone [https://github.com/Jui-Ramteke/NexScreener-AI-Pipeline.git](https://github.com/Jui-Ramteke/NexScreener-AI-Pipeline.git)
cd NexScreener-AI-Pipeline
```
# 🎥 Project Demo Video
Watch the complete project walkthrough and UI demonstration here:
https://drive.google.com/file/d/1yC9VTFKNG9mauqJ7x6ReRulOAoVi1lnt/view?usp=sharing

# 📂 Repository Structure

NexScreener-AI-Pipeline/
│
├── images/                  # Contains UI screenshots
│   ├── 1.png
│   ├── 2.png
│   └── 3.png
├── app.py                   # Main Streamlit application and ML logic
├── requirements.txt         # Python package dependencies
├── .gitignore               # Ignored files (pycache, venv, etc.)
└── README.md                # Project documentation

# 👨‍💻 Author Jui Ramteke

Email: juiramteke20@gmail.com

GitHub: https://github.com/Jui-Ramteke

LinkedIn: https://www.linkedin.com/in/jui-ramteke/

Instagram: https://www.instagram.com/jui_ramteke_/