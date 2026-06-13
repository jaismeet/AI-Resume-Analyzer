# AI Resume Analyzer

AI Resume Analyzer is an AI-powered resume analysis tool that compares resumes with job descriptions and generates ATS-style match scores. It includes PDF/DOCX/TXT resume upload support, NLP-based skill extraction, semantic similarity scoring, matched and missing keyword detection, section-wise scoring, and downloadable resume improvement suggestions.

## Resume Project Bullet

**AI Resume Analyzer | React.js, Python, FastAPI, NLP, Generative AI**  
Developed an AI-powered resume analysis tool that compares resumes with job descriptions and generates ATS-style match scores. Built NLP-based skill extraction, matched/missing keyword detection, resume improvement suggestions, and backend APIs using FastAPI for real-time resume feedback.

## Features

- Upload resumes as PDF, DOCX, or TXT files.
- Paste a target job description.
- Generate an ATS-style overall match score.
- Use semantic similarity instead of only keyword matching.
- Extract matched and missing keywords from the job description.
- Score resume sections: Skills, Experience, Projects, and Education.
- Generate practical resume improvement suggestions.
- Download suggestions as Markdown or PDF reports.
- Use optional Google Gemini for generative suggestions and embedding-based similarity.

## Tech Stack

- Frontend: React.js, Vite, CSS
- Backend: Python, FastAPI
- NLP/AI: TF-IDF semantic similarity, keyword extraction, optional Google Gemini
- Resume parsing: PyPDF2, python-docx

## Project Structure

```text
AI-Resume-Analyzer/
  backend/
    app/
      analyzer.py
      main.py
      parsers.py
    requirements.txt
    .env.example
  frontend/
    src/
      App.jsx
      main.jsx
      styles.css
    index.html
    package.json
    vite.config.js
```

## Backend Setup

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
uvicorn app.main:app --reload --port 8000
```

Set `GOOGLE_API_KEY` in `backend/.env` if you want Gemini-powered suggestions. The app still works without it using local NLP scoring.

## Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Open the Vite URL shown in the terminal. By default, the frontend expects the API at `http://localhost:8000`.

## API

### `POST /api/analyze`

Form fields:

- `resume`: PDF, DOCX, or TXT resume file.
- `job_description`: target job description text.

Returns:

- overall ATS score
- semantic score
- keyword score
- section-wise score breakdown
- matched keywords
- missing keywords
- recommendations
- downloadable suggestion content
