import re
from typing import Dict, List, Optional, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import textstat
except ImportError:
    textstat = None

try:
    import language_tool_python
except ImportError:
    language_tool_python = None


# --- Text Processing Utilities ---

def normalize(s: str) -> str:
    """Lowercase, remove special chars, and normalize whitespace."""
    s = s.lower()
    s = re.sub(r"[^a-z0-9+.#/\- ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# --- Skill Extraction ---

DEFAULT_SKILLS = {
    "python", "java", "c", "c++", "c#", ".net", "javascript", "typescript",
    "node", "node.js", "react", "angular", "vue", "django", "flask",
    "spring", "fastapi", "sql", "mysql", "postgres", "mongodb", "redis",
    "elasticsearch", "aws", "azure", "gcp", "docker", "kubernetes",
    "terraform", "linux", "pandas", "numpy", "scikit-learn", "sklearn",
    "tensorflow", "pytorch", "nlp", "llm", "machine learning",
    "deep learning", "data science", "etl", "airflow",
}

SKILL_SYNONYMS = {
    "js": "javascript", "ts": "typescript", "tf": "tensorflow",
    "scikit learn": "scikit-learn", "ml": "machine learning",
    "dl": "deep learning", "postgresql": "postgres",
}


def canonicalize_skill(tok: str) -> str:
    """Map skill synonyms to a canonical form."""
    t = tok.strip().lower()
    return SKILL_SYNONYMS.get(t, t)


def extract_skills(
        text: str, custom_list: Optional[List[str]] = None
) -> List[str]:
    """Extract a sorted list of unique skills from text."""
    # ... (rest of the function remains the same, it's already clean)
    normalized_text = normalize(text)
    toks = normalized_text.split()
    found_skills = set()

    # Match single words and known bigrams
    for t in toks:
        c = canonicalize_skill(t)
        if c in DEFAULT_SKILLS:
            found_skills.add(c)

    bigrams = zip(toks, toks[1:])
    for a, b in bigrams:
        bigram = canonicalize_skill(f"{a} {b}")
        if bigram in DEFAULT_SKILLS:
            found_skills.add(bigram)

    # Match custom skills provided in requirements
    if custom_list:
        for s in custom_list:
            s_norm = canonicalize_skill(s)
            if s_norm in normalized_text:
                found_skills.add(s_norm)

    return sorted(list(found_skills))


# --- Fit Scoring Logic ---

def tfidf_cosine(a: str, b: str) -> float:
    """Calculate cosine similarity between two strings using TF-IDF."""
    try:
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform([a, b])
        return float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])
    except ValueError:
        return 0.0


def compute_fit(requirements: dict, resume_text: str) -> Tuple[float, dict]:
    """
    Calculate a candidate's fit score for an internship based on their resume.
    """
    # ... (logic is the same, just formatted for PEP 8)
    req_text_parts = requirements.get("skills", []) + requirements.get("education", [])
    if requirements.get("experience"):
        req_text_parts.append(f"{requirements['experience']} years experience")
    req_text = " ".join(req_text_parts)

    sim = tfidf_cosine(req_text, resume_text)

    req_skills = {canonicalize_skill(s) for s in requirements.get("skills", [])}
    cand_skills = set(extract_skills(resume_text, custom_list=list(req_skills)))

    jaccard = len(req_skills & cand_skills) / len(req_skills) if req_skills else 1.0
    skills_score = int(round(jaccard * 100))

    # Experience Score
    req_years = requirements.get("experience", 0)
    cand_years = max(
        [float(m.group(1)) for m in re.finditer(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)", resume_text, re.I)] or [0]
    )
    if not req_years:
        exp_score = 100
    else:
        ratio = min(1.0, cand_years / req_years)
        exp_score = int(40 + 60 * ratio)  # Scale from 40 to 100

    # Education Score (Simplified for clarity)
    edu_score = 70 if any(kw in resume_text.lower() for kw in ["b.tech", "bachelor", "master", "mca"]) else 40

    weights = {"skills": 0.60, "experience": 0.25, "education": 0.15}
    overall = (
            skills_score * weights["skills"] +
            exp_score * weights["experience"] +
            edu_score * weights["education"]
    )
    overall = 0.9 * overall + 0.1 * (sim * 100)

    breakdown = {
        "skills_score": skills_score,
        "experience_score": exp_score,
        "education_score": edu_score,
        "semantic_similarity": int(round(sim * 100)),
        "matched_skills": sorted(list(req_skills & cand_skills)),
        "missing_skills": sorted(list(req_skills - cand_skills)),
    }
    return round(overall, 2), breakdown


# --- Resume Quality Analysis (Enhanced) ---

ACTION_VERBS = ["built", "developed", "designed", "led", "optimized", "implemented"]
GENERIC_PHRASES = ["responsible for", "worked on", "team player", "duties included"]
PASSIVE_HINT_PATTERN = re.compile(r"\b(?:was|were|is|are|been)\b\s+\w+ed\b", re.I)


def resume_quality(resume_text: str) -> Dict[str, object]:
    """
    Analyzes resume text for quality and provides actionable feedback
    with context for each issue.
    """
    suggestions = []

    # Generic phrasing check
    for phrase in GENERIC_PHRASES:
        if phrase in resume_text.lower():
            suggestions.append({
                "message": "Avoid generic phrases. Use specific action verbs to describe your impact.",
                "context": phrase
            })

    # Passive voice check
    for match in PASSIVE_HINT_PATTERN.finditer(resume_text):
        suggestions.append({
            "message": "Prefer active voice ('I built X') over passive voice ('X was built').",
            "context": match.group(0)
        })

    # Action verb check
    if not any(verb in resume_text.lower() for verb in ACTION_VERBS):
        suggestions.append({
            "message": "Start bullet points with strong action verbs like 'developed', 'optimized', or 'led'.",
            "context": None
        })

    # Readability and grammar (optional)
    readability = {}
    if textstat:
        try:
            readability['flesch_reading_ease'] = textstat.flesch_reading_ease(resume_text)
        except Exception:
            pass

    grammar_issues = []
    if language_tool_python:
        try:
            tool = language_tool_python.LanguageTool("en-US")
            matches = tool.check(resume_text)
            seen = set()
            for m in matches:
                # Avoid overly simple or common "errors"
                if m.ruleId in ['MORFOLOGIK_RULE_EN_US', 'UPPERCASE_SENTENCE_START']:
                    continue

                context_snippet = m.context[m.offsetInContext:m.offsetInContext + m.errorLength]
                if context_snippet not in seen and len(grammar_issues) < 5:
                    grammar_issues.append({
                        "message": m.message,
                        "context": context_snippet
                    })
                    seen.add(context_snippet)
        except Exception:
            pass  # Fail silently if Java isn't installed

    return {
        "readability": readability,
        "grammar_issues": grammar_issues,
        "suggestions": suggestions,
    }
