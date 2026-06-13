from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from dotenv import load_dotenv
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()


SECTION_ALIASES = {
    "skills": {
        "skills",
        "technical skills",
        "technologies",
        "core competencies",
        "tools",
        "tech stack",
    },
    "experience": {
        "experience",
        "work experience",
        "professional experience",
        "employment",
        "career history",
        "internship",
        "internships",
    },
    "projects": {
        "projects",
        "personal projects",
        "academic projects",
        "selected projects",
        "project experience",
    },
    "education": {
        "education",
        "academics",
        "academic background",
        "qualification",
        "qualifications",
    },
}

SECTION_WEIGHTS = {
    "skills": 0.35,
    "experience": 0.30,
    "projects": 0.25,
    "education": 0.10,
}

TECH_KEYWORDS = {
    "ai",
    "a/b testing",
    "agile",
    "algorithm",
    "analytics",
    "angular",
    "api",
    "aws",
    "azure",
    "backend",
    "beautifulsoup",
    "bert",
    "bootstrap",
    "c",
    "c++",
    "ci/cd",
    "classification",
    "cloud",
    "computer vision",
    "css",
    "data analysis",
    "data engineering",
    "data visualization",
    "deep learning",
    "devops",
    "django",
    "docker",
    "dashboard",
    "dashboard ui",
    "embedding",
    "embeddings",
    "etl",
    "express",
    "fastapi",
    "figma",
    "flask",
    "frontend",
    "generative ai",
    "git",
    "github",
    "gcp",
    "graphql",
    "html",
    "hugging face",
    "java",
    "javascript",
    "jenkins",
    "jira",
    "kubernetes",
    "langchain",
    "large language model",
    "llm",
    "machine learning",
    "matplotlib",
    "mongodb",
    "mysql",
    "natural language processing",
    "next.js",
    "nlp",
    "node.js",
    "numpy",
    "openai",
    "pandas",
    "pdf parsing",
    "postgresql",
    "power bi",
    "python",
    "pytorch",
    "react",
    "react.js",
    "regression",
    "rest api",
    "resume matching",
    "resume screening",
    "scikit-learn",
    "seaborn",
    "selenium",
    "semantic search",
    "sql",
    "sqlite",
    "streamlit",
    "tailwind",
    "tensorflow",
    "typescript",
    "ui/ux",
    "vite",
    "web scraping",
}

GENERIC_JOB_TERMS = {
    "ability",
    "applications",
    "candidate",
    "description",
    "developer",
    "experience",
    "ideal",
    "job",
    "looking",
    "need",
    "preferred",
    "requires",
    "responsibilities",
    "role",
    "team",
    "work",
}

ACTION_VERBS = {
    "automated",
    "built",
    "created",
    "delivered",
    "deployed",
    "designed",
    "developed",
    "engineered",
    "implemented",
    "improved",
    "integrated",
    "launched",
    "led",
    "optimized",
    "reduced",
    "scaled",
    "shipped",
}


@dataclass
class KeywordMatch:
    matched: list[str]
    missing: list[str]
    coverage: float


def analyze_resume(resume_text: str, job_description: str) -> dict:
    cleaned_resume = normalize_text(resume_text)
    cleaned_job = normalize_text(job_description)

    if len(cleaned_resume.split()) < 20:
        raise ValueError("Resume text is too short to analyze.")
    if len(cleaned_job.split()) < 20:
        raise ValueError("Job description is too short to analyze.")

    sections = extract_sections(resume_text)
    jd_keywords = extract_keywords(job_description, max_keywords=36)
    keyword_match = compare_keywords(cleaned_resume, jd_keywords)

    semantic = get_semantic_similarity(cleaned_resume, cleaned_job)
    section_scores = score_sections(sections, cleaned_job, jd_keywords)
    section_score = weighted_section_score(section_scores)
    keyword_score = round(keyword_match.coverage * 100)

    ats_score = clamp_score(
        round((semantic * 100 * 0.45) + (keyword_score * 0.35) + (section_score * 0.20))
    )

    suggestions = build_recommendations(
        sections=sections,
        missing_keywords=keyword_match.missing,
        matched_keywords=keyword_match.matched,
        section_scores=section_scores,
        ats_score=ats_score,
    )
    ai_suggestions = get_gemini_suggestions(
        resume_text=resume_text,
        job_description=job_description,
        missing_keywords=keyword_match.missing,
        section_scores=section_scores,
    )
    if ai_suggestions:
        suggestions = [*suggestions, *ai_suggestions]

    downloadable = build_downloadable_suggestions(
        ats_score=ats_score,
        semantic_score=round(semantic * 100),
        keyword_score=keyword_score,
        section_scores=section_scores,
        matched_keywords=keyword_match.matched,
        missing_keywords=keyword_match.missing,
        recommendations=suggestions,
    )

    return {
        "overall_score": ats_score,
        "semantic_score": round(semantic * 100),
        "keyword_score": keyword_score,
        "section_score": section_score,
        "section_scores": section_scores,
        "matched_keywords": keyword_match.matched,
        "missing_keywords": keyword_match.missing,
        "recommendations": suggestions,
        "downloadable_suggestions": downloadable,
        "resume_word_count": len(cleaned_resume.split()),
        "job_description_word_count": len(cleaned_job.split()),
    }


def normalize_text(text: str) -> str:
    text = text.replace("\u2022", " ")
    text = re.sub(r"[^a-zA-Z0-9+#./\s-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.lower().strip()


def extract_sections(resume_text: str) -> dict[str, str]:
    sections = {name: "" for name in SECTION_ALIASES}
    current_section: str | None = None
    bucket: dict[str, list[str]] = {name: [] for name in SECTION_ALIASES}

    for raw_line in resume_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        heading = normalize_heading(line)
        matched_section = section_for_heading(heading)
        if matched_section:
            current_section = matched_section
            continue

        if current_section:
            bucket[current_section].append(line)

    for section, lines in bucket.items():
        sections[section] = "\n".join(lines).strip()

    if not any(sections.values()):
        sections["skills"] = infer_skill_like_text(resume_text)
        sections["experience"] = resume_text

    for section in sections:
        if not sections[section] and section != "education":
            sections[section] = infer_section_fallback(section, resume_text)

    return sections


def normalize_heading(line: str) -> str:
    compact = re.sub(r"[:|_-]+$", "", line.strip().lower())
    compact = re.sub(r"\s+", " ", compact)
    return compact


def section_for_heading(heading: str) -> str | None:
    if len(heading.split()) > 5:
        return None
    for section, aliases in SECTION_ALIASES.items():
        if heading in aliases:
            return section
    return None


def infer_skill_like_text(resume_text: str) -> str:
    normalized = normalize_text(resume_text)
    found = [term for term in TECH_KEYWORDS if term in normalized]
    return ", ".join(sorted(found))


def infer_section_fallback(section: str, resume_text: str) -> str:
    lines = [line.strip() for line in resume_text.splitlines() if line.strip()]
    if section == "skills":
        return infer_skill_like_text(resume_text)
    if section == "projects":
        return "\n".join(line for line in lines if "project" in line.lower())
    if section == "experience":
        return "\n".join(
            line
            for line in lines
            if any(verb in normalize_text(line).split() for verb in ACTION_VERBS)
        )
    return ""


def extract_keywords(job_description: str, max_keywords: int = 36) -> list[str]:
    normalized = normalize_text(job_description)
    tech_matches = [
        term
        for term in sorted(TECH_KEYWORDS, key=lambda value: (-len(value.split()), -len(value), value))
        if keyword_found(normalized, term)
    ]
    phrase_matches = extract_statistical_phrases(job_description, max_keywords=max_keywords)

    merged = []
    seen = set()
    seen_identities = set()
    covered_single_tokens = set()
    for keyword in [*tech_matches, *phrase_matches]:
        keyword = keyword.strip().lower()
        identity = tuple(canonical_tokens(keyword))
        if len(keyword) < 2 or keyword in seen or identity in seen_identities or not identity:
            continue
        if len(identity) == 1 and (identity[0] in GENERIC_JOB_TERMS or identity[0] in covered_single_tokens):
            continue
        if len(identity) > 1 and any(token in GENERIC_JOB_TERMS for token in identity):
            continue
        if len(identity) > 1 and all(token in covered_single_tokens for token in identity):
            continue
        seen.add(keyword)
        seen_identities.add(identity)
        covered_single_tokens.update(identity)
        merged.append(keyword)
        if len(merged) >= max_keywords:
            break
    return merged


def extract_statistical_phrases(text: str, max_keywords: int) -> list[str]:
    try:
        vectorizer = CountVectorizer(
            stop_words="english",
            ngram_range=(1, 3),
            max_features=120,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z+#./-]{1,}\b",
        )
        matrix = vectorizer.fit_transform([text])
        counts = np.asarray(matrix.sum(axis=0)).ravel()
        features = vectorizer.get_feature_names_out()
        ranked = sorted(zip(features, counts), key=lambda item: (-item[1], len(item[0])))
        phrases = []
        for phrase, _count in ranked:
            words = phrase.split()
            if all(word in ENGLISH_STOP_WORDS for word in words):
                continue
            if len(words) == 1 and words[0] in GENERIC_JOB_TERMS:
                continue
            if len(words) > 1 and all(word in GENERIC_JOB_TERMS for word in words):
                continue
            if len(words) == 1 and phrase not in TECH_KEYWORDS and len(phrase) < 4:
                continue
            phrases.append(phrase)
            if len(phrases) >= max_keywords:
                break
        return phrases
    except ValueError:
        return []


def compare_keywords(resume_text: str, jd_keywords: Iterable[str]) -> KeywordMatch:
    matched = []
    missing = []

    for keyword in jd_keywords:
        if keyword_found(resume_text, keyword):
            matched.append(keyword)
        else:
            missing.append(keyword)

    total = len(matched) + len(missing)
    coverage = len(matched) / total if total else 0.0
    return KeywordMatch(matched=matched, missing=missing, coverage=coverage)


def keyword_found(text: str, keyword: str) -> bool:
    normalized_text = normalize_text(text)
    pattern = keyword_to_pattern(keyword)
    if re.search(pattern, normalized_text, flags=re.IGNORECASE):
        return True

    text_tokens = set(canonical_tokens(normalized_text))
    keyword_tokens = canonical_tokens(keyword)
    if not keyword_tokens:
        return False

    if len(keyword_tokens) == 1:
        return keyword_tokens[0] in text_tokens

    return all(token in text_tokens for token in keyword_tokens)


def canonical_tokens(text: str) -> list[str]:
    normalized = normalize_text(text)
    normalized = normalized.replace(".js", " js")
    normalized = normalized.replace("apis", "api")
    tokens = re.findall(r"[a-zA-Z0-9+#]+", normalized)
    return [stem_token(token) for token in tokens if token not in ENGLISH_STOP_WORDS]


def stem_token(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return f"{token[:-3]}y"
    if len(token) > 3 and token.endswith("es"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s"):
        return token[:-1]
    return token


def keyword_to_pattern(keyword: str) -> str:
    escaped = re.escape(keyword)
    escaped = escaped.replace(r"\ ", r"\s+")
    return rf"(?<![a-zA-Z0-9]){escaped}s?(?![a-zA-Z0-9])"


def get_semantic_similarity(left: str, right: str) -> float:
    google_score = get_google_embedding_similarity(left, right)
    if google_score is not None:
        return google_score
    return get_tfidf_similarity(left, right)


def get_tfidf_similarity(left: str, right: str) -> float:
    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9+#./-]{1,}\b",
        )
        matrix = vectorizer.fit_transform([left, right])
        raw_score = float(cosine_similarity(matrix[0], matrix[1])[0][0])
        return min(1.0, math.sqrt(max(raw_score, 0.0)) * 1.05)
    except ValueError:
        return 0.0


def get_google_embedding_similarity(left: str, right: str) -> float | None:
    if os.getenv("USE_GOOGLE_AI", "false").lower() not in {"1", "true", "yes"}:
        return None
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return None

    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        model = os.getenv("GEMINI_EMBEDDING_MODEL", "models/text-embedding-004")
        left_embedding = genai.embed_content(model=model, content=left, task_type="retrieval_document")
        right_embedding = genai.embed_content(model=model, content=right, task_type="retrieval_query")
        left_values = np.array(left_embedding["embedding"], dtype=float)
        right_values = np.array(right_embedding["embedding"], dtype=float)
        denominator = np.linalg.norm(left_values) * np.linalg.norm(right_values)
        if denominator == 0:
            return None
        return float(np.dot(left_values, right_values) / denominator)
    except Exception:
        return None


def score_sections(
    sections: dict[str, str],
    job_description: str,
    jd_keywords: list[str],
) -> dict[str, dict]:
    scores = {}
    for section_name, section_text in sections.items():
        normalized_section = normalize_text(section_text)
        section_keywords = compare_keywords(normalized_section, jd_keywords)
        semantic = get_tfidf_similarity(normalized_section, job_description) if normalized_section else 0.0
        structure_bonus = 12 if normalized_section else 0

        if section_name == "skills":
            score = round(structure_bonus + (section_keywords.coverage * 72) + (semantic * 16))
        elif section_name == "education":
            score = round(structure_bonus + (min(len(normalized_section.split()) / 18, 1) * 58) + (semantic * 20))
        else:
            metric_bonus = 8 if re.search(r"\b\d+(\.\d+)?%|\b\d+x\b|\b\d+\+?\b", normalized_section) else 0
            action_bonus = 8 if any(verb in normalized_section.split() for verb in ACTION_VERBS) else 0
            score = round(
                structure_bonus
                + (semantic * 45)
                + (section_keywords.coverage * 27)
                + metric_bonus
                + action_bonus
            )

        scores[section_name] = {
            "score": clamp_score(score),
            "semantic_score": clamp_score(round(semantic * 100)),
            "keyword_coverage": clamp_score(round(section_keywords.coverage * 100)),
            "matched_keywords": section_keywords.matched[:10],
            "missing_keywords": section_keywords.missing[:10],
            "present": bool(normalized_section),
        }
    return scores


def weighted_section_score(section_scores: dict[str, dict]) -> int:
    score = 0.0
    for section, weight in SECTION_WEIGHTS.items():
        score += section_scores.get(section, {}).get("score", 0) * weight
    return clamp_score(round(score))


def clamp_score(value: int | float) -> int:
    if math.isnan(value):
        return 0
    return max(0, min(100, int(value)))


def build_recommendations(
    sections: dict[str, str],
    missing_keywords: list[str],
    matched_keywords: list[str],
    section_scores: dict[str, dict],
    ats_score: int,
) -> list[str]:
    recommendations = []

    if ats_score < 70:
        recommendations.append(
            "Align the resume headline and summary more closely with the target role before submitting."
        )
    else:
        recommendations.append(
            "The resume is reasonably aligned. Improve final ATS fit by adding the most important missing keywords naturally."
        )

    if missing_keywords:
        top_missing = ", ".join(missing_keywords[:8])
        recommendations.append(
            f"Add evidence for these job-description keywords where truthful: {top_missing}."
        )

    if len(matched_keywords) < 8:
        recommendations.append(
            "Include a focused technical skills section with exact tools, frameworks, and AI/ML methods from the job description."
        )

    for section, payload in section_scores.items():
        if not payload["present"]:
            recommendations.append(f"Add a clearly labeled {section.title()} section to improve ATS parsing.")
        elif payload["score"] < 55:
            recommendations.append(
                f"Strengthen the {section.title()} section with role-specific keywords and measurable achievements."
            )

    experience_text = normalize_text(sections.get("experience", ""))
    if not re.search(r"\b\d+(\.\d+)?%|\b\d+x\b|\b\d+\+?\b", experience_text):
        recommendations.append(
            "Quantify experience bullets with metrics such as accuracy lift, time saved, users served, or processing speed."
        )

    if not any(verb in experience_text.split() for verb in ACTION_VERBS):
        recommendations.append(
            "Start more bullets with strong action verbs such as built, automated, deployed, optimized, or integrated."
        )

    return dedupe(recommendations)[:12]


def get_gemini_suggestions(
    resume_text: str,
    job_description: str,
    missing_keywords: list[str],
    section_scores: dict[str, dict],
) -> list[str]:
    if os.getenv("USE_GOOGLE_AI", "false").lower() not in {"1", "true", "yes"}:
        return []
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return []

    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
        model = genai.GenerativeModel(model_name)
        prompt = (
            "You are an ATS resume reviewer. Give 4 concise, truthful resume improvement "
            "suggestions. Do not invent experience. Focus on missing keywords, measurable bullets, "
            "and section structure.\n\n"
            f"Missing keywords: {', '.join(missing_keywords[:12])}\n"
            f"Section scores: {section_scores}\n"
            f"Resume:\n{resume_text[:5000]}\n\n"
            f"Job description:\n{job_description[:5000]}"
        )
        response = model.generate_content(prompt)
        text = getattr(response, "text", "") or ""
        suggestions = [
            re.sub(r"^\s*[-*\d.)]+\s*", "", line).strip()
            for line in text.splitlines()
            if line.strip()
        ]
        return [suggestion for suggestion in suggestions if len(suggestion) > 20][:4]
    except Exception:
        return []


def build_downloadable_suggestions(
    ats_score: int,
    semantic_score: int,
    keyword_score: int,
    section_scores: dict[str, dict],
    matched_keywords: list[str],
    missing_keywords: list[str],
    recommendations: list[str],
) -> str:
    lines = [
        "# AI Resume Analyzer Suggestions",
        "",
        f"Overall ATS Score: {ats_score}/100",
        f"Semantic Match Score: {semantic_score}/100",
        f"Keyword Match Score: {keyword_score}/100",
        "",
        "## Section Scores",
    ]

    for section, payload in section_scores.items():
        lines.append(f"- {section.title()}: {payload['score']}/100")

    lines.extend(["", "## Matched Keywords"])
    lines.append(", ".join(matched_keywords) if matched_keywords else "No strong keyword matches found.")

    lines.extend(["", "## Missing Keywords To Add Truthfully"])
    lines.append(", ".join(missing_keywords) if missing_keywords else "No major missing keywords found.")

    lines.extend(["", "## Recommended Improvements"])
    for index, recommendation in enumerate(recommendations, start=1):
        lines.append(f"{index}. {recommendation}")

    lines.extend(
        [
            "",
            "## Suggested Resume Update Pattern",
            "- Add a 2-3 line summary that mirrors the target role and core skills.",
            "- Keep a dedicated Skills section with exact tools and AI/ML keywords.",
            "- Rewrite experience bullets as: Action verb + technical method + measurable result.",
            "- Add project bullets that mention datasets, models, APIs, deployment, and impact.",
        ]
    )
    return "\n".join(lines)


def dedupe(items: Iterable[str]) -> list[str]:
    seen = set()
    output = []
    for item in items:
        key = item.lower()
        if key not in seen:
            output.append(item)
            seen.add(key)
    return output


def keyword_frequency(text: str) -> list[dict]:
    normalized = normalize_text(text)
    words = [
        word
        for word in normalized.split()
        if word not in ENGLISH_STOP_WORDS and len(word) > 2
    ]
    counts = Counter(words)
    return [{"keyword": word, "count": count} for word, count in counts.most_common(20)]
