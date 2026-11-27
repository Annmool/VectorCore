"""Compose answers locally from permission-scoped retrieval evidence."""

import calendar
import re

from vectordb.retrieval.bm25 import BM25Index


STOP_WORDS = set(
    "a an and are at be by can could do does for from get how i in is it me my of on or "
    "our please should tell the their them they this to use was what when where which "
    "who why will with would you your".split()
)
PROFILE_SECTIONS = {
    "summary": "Profile",
    "education": "Education",
    "experience": "Experience",
    "skills": "Skills",
    "projects": "Projects",
}
SECTION_HEADINGS = {
    "summary": ("summary", "profile", "professional summary", "objective"),
    "education": ("education", "academic background", "qualifications"),
    "experience": ("experience", "work experience", "professional experience", "internships"),
    "skills": ("skills", "technical skills", "core skills", "competencies"),
    "projects": ("projects", "academic projects", "selected projects", "personal projects"),
}
HEADINGS = {heading: field for field, headings in SECTION_HEADINGS.items() for heading in headings}
EXTRA_HEADINGS = {"certifications", "achievements", "awards", "interests", "languages", "references"}
QUERY_FIELDS = {
    "education": {"education", "study", "studied", "degree", "university", "college"},
    "experience": {"experience", "internship", "internships", "employment"},
    "skills": {"skills", "technologies", "technical", "languages"},
    "projects": {"project", "projects"},
}
MONTHS = {month.casefold(): calendar.month_name[i]
          for names in (calendar.month_abbr, calendar.month_name) for i, month in enumerate(names) if month}
MONTH = "|".join(sorted(MONTHS, key=len, reverse=True))
EXPECTED_DATE = re.compile(rf"\b({MONTH})\.?\s+(\d{{4}})\s*\(expected\)", re.IGNORECASE)
ROLE_DATES = re.compile(
    rf"\s+({MONTH})\.?\s*[-–—]\s*({MONTH})\.?\s+(\d{{4}})\s*$", re.IGNORECASE
)


def profile_request(query):
    cleaned = query.strip().rstrip("?.!")
    name = re.fullmatch(r"who\s+(?:is|was)\s+(.+)|tell me about\s+(.+)", cleaned, re.IGNORECASE)
    if name:
        return (name.group(1) or name.group(2)).strip(), None
    terms = set(BM25Index.tokenize(cleaned))
    field = next((field for field, words in QUERY_FIELDS.items() if terms & words), None)
    possessive = re.search(r"\b(?:are|is|about|list)\s+(.+?)[’']s\s", cleaned, re.IGNORECASE)
    if field and possessive:
        return possessive.group(1).strip(), field
    study = re.fullmatch(r"(?:where|what) did (.+?) (?:study|go to (?:college|university))",
                         cleaned, re.IGNORECASE)
    if study:
        return study.group(1).strip(), "education"
    if field and terms & {"my", "resume", "cv", "résumé"}:
        return None, field
    return None


def profile_identity(candidates, name, *, headers=()):
    """Prefer exact names, then match a unique name in résumé headers."""
    expected = _normalize(name) if name else None
    if expected and " " not in expected:
        matches = {}
        for header in headers:
            metadata = header["metadata"]
            lines = [line for line in header["text"].splitlines() if line.strip()]
            if not (_is_resume_file(metadata["filename"]) or
                    any(_normalize(line) in HEADINGS for line in lines)):
                continue
            for line in lines[:3]:
                if _normalize(line) == expected or _matches_name_heading(line, expected):
                    matches[(metadata["document_id"], metadata["version"])] = _clean_heading(line)
                    break
        return matches

    exact = {}
    for candidate in [*headers, *candidates]:
        metadata = candidate["metadata"]
        identity = (metadata["document_id"], metadata["version"])
        if expected:
            for line in candidate["text"].splitlines():
                if _normalize(line) == expected:
                    exact[identity] = _clean_heading(line)
                    break
        elif _is_resume_file(metadata["filename"]):
            exact[identity] = None
    return exact


def _is_resume_file(filename):
    return bool(re.search(r"(?:^|[\W_])(?:résumé|resume|cv)(?:[\W_]|$)", filename, re.IGNORECASE))


def _normalize(line):
    return " ".join(re.findall(r"[^\W_]+", line.casefold()))


def _clean_heading(line):
    return line.strip().strip("#* ").strip()


def _matches_name_heading(line, expected):
    words = _clean_heading(line).replace("-", " ").replace("’", "'").split()
    if not 2 <= len(words) <= 6:
        return False
    if not all(
        word.replace("'", "").isalpha() and
        (word[0].isupper() or word in {"da", "de", "del", "van", "von"})
        for word in words
    ):
        return False
    return expected in _normalize(" ".join(words)).split()


def _citation(candidate, excerpt):
    metadata = {key: value for key, value in candidate["metadata"].items() if key != "text"}
    return {
        **metadata, "excerpt": excerpt, "chunk_id": candidate["id"],
        "dense_rank": candidate.get("dense_rank"), "bm25_rank": candidate.get("bm25_rank"),
    }


def _join_overlapping_passages(passages):
    """Restore text cut by the workspace's 100-character chunk overlap."""
    merged = []
    for passage in passages:
        text = passage["text"]
        if merged and passage["metadata"]["page"] == merged[-1]["metadata"]["page"]:
            previous = merged[-1]["text"]
            limit = min(100, len(previous), len(text))
            for size in range(limit, 19, -1):
                if previous.endswith(text[:size]):
                    merged[-1]["text"] += text[size:]
                    merged[-1]["dense_rank"] = merged[-1]["bm25_rank"] = None
                    break
            else:
                merged.append(dict(passage))
        else:
            merged.append(dict(passage))
    return merged


def _sentence(text):
    return text if text.endswith((".", "!", "?")) else f"{text}."


def _article(text):
    if re.match(r"^(?:a|an|the)\s", text, re.IGNORECASE):
        return text
    return f"{'an' if text[0].casefold() in 'aeiou' else 'a'} {text}"


def _list_items(items):
    if len(items) < 2:
        return "".join(items)
    if len(items) == 2:
        return " and ".join(items)
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def _education(name, lines):
    institution = next((line for line in lines if re.search(
        r"\b(university|institute|college|school|academy)\b", line, re.IGNORECASE
    ) and not re.search(r"\b(?:bachelor|master)\s+of\b", line, re.IGNORECASE)), "")
    qualification = next((line for line in lines if re.search(
        r"\b(integrated|b\.?tech|m\.?tech|b\.?sc|m\.?sc|bachelor|master|ph\.?d|mba|diploma)\b",
        line, re.IGNORECASE,
    )), "")
    if not qualification:
        return _sentence(f"The listed institution is {institution}") if institution else None
    expected = EXPECTED_DATE.search(qualification) or EXPECTED_DATE.search(" ".join(lines))
    degree = qualification.split("|", 1)[0]
    degree = EXPECTED_DATE.sub("", degree).rstrip(" ,.;")
    subject = f"{name}’s résumé" if name else "The résumé"
    if degree.startswith("Integrated "):
        degree = degree[0].lower() + degree[1:]
    sentence = f"{subject} lists {_article(degree)}"
    if institution and institution != qualification:
        sentence += f" at {institution}"
    if expected:
        month, year = expected.groups()
        sentence += f", with graduation expected in {MONTHS[month.casefold()]} {year}"
    return _sentence(sentence)


def _experience(name, lines):
    entry = lines[0]
    dates = ROLE_DATES.search(entry)
    when = ""
    if dates:
        start, end, year = dates.groups()
        when = f" from {MONTHS[start.casefold()]} to {MONTHS[end.casefold()]} {year}"
        entry = entry[:dates.start()].rstrip()
    employers = entry.split("|", 1)
    placement = re.split(r"\s+at\s+", entry, maxsplit=1, flags=re.IGNORECASE)
    answer = None
    details = lines
    if len(employers) == 2:
        employer, role = (part.strip() for part in employers)
    elif len(placement) == 2:
        role, employer = placement
    else:
        employer, role = "", entry
    if role and (employer or re.search(
        r"\b(intern|engineer|developer|analyst|manager|designer|associate|consultant|researcher)\b",
        role, re.IGNORECASE,
    )) and not role.casefold().startswith(("built ", "developed ", "designed ", "created ")):
        answer = f"Professional experience includes {_article(role)} role"
        if employer:
            answer += f" at {employer}"
        answer = _sentence(answer + when)
        details = lines[1:]
    for line in details:
        action = re.match(
            r"^(built|developed|designed|created|implemented|led|managed|analyzed|wrote|improved)\s+(.+?)(?:,|$)",
            line, re.IGNORECASE,
        )
        if action and len(action.group(2).split()) >= 3:
            verb, detail = action.groups()
            person = name or "The candidate"
            example = _sentence(f"{person} {verb.lower()} {detail.strip()}")
            return f"{answer} {example}" if answer else example
    return answer


def _profile_sentence(name, field, lines):
    if field == "education":
        return _education(name, lines)
    if field == "experience":
        return _experience(name, lines)
    if field == "skills":
        items = []
        for line in lines:
            for item in re.split(r"[,|;]", line):
                item = re.sub(r"^and\s+", "", item.strip(" ."), flags=re.IGNORECASE)
                if item and item not in items:
                    items.append(item)
        return _sentence(f"Listed skills include {_list_items(items[:5])}") if items else None
    if field == "projects":
        line = lines[0]
        if re.match(r"^(Built|Developed|Designed|Created|Implemented)\s", line):
            return _sentence(f"The candidate {line[0].lower()}{line[1:]}")
        return _sentence(f"Projects listed in the résumé include {line.split('|', 1)[0].strip()}")
    return _sentence(lines[0])


def answer_profile(name, requested, passages):
    wanted = (requested,) if requested else tuple(PROFILE_SECTIONS)
    sections = {}
    current = None
    for passage in _join_overlapping_passages(passages):
        for raw in passage["text"].splitlines():
            line = raw.strip().lstrip("#-*•▪◦● ").strip()
            if name and _normalize(line) == _normalize(name):
                name = line
            heading, separator, content = line.partition(":")
            label = _normalize(heading)
            if label in HEADINGS or label in EXTRA_HEADINGS:
                current = HEADINGS.get(label)
                line = content.strip() if separator else ""
            if (current in wanted and (len(line.split()) >= 2 or current == "skills" and line)
                    and "@" not in line and not re.search(r"https?://|www\.", line, re.IGNORECASE)):
                items = sections.setdefault(current, [])
                if len(items) < 3 and all(_normalize(text) != _normalize(line) for text, _ in items):
                    items.append((line, passage))

    facts, citations = [], []
    for field in wanted:
        items = sections.get(field, [])
        if not items:
            continue
        source = items[0][1]
        lines = [text for text, passage in items if passage["id"] == source["id"]]
        sentence = _profile_sentence(name, field, lines)
        if not sentence:
            continue
        facts.append(f"{sentence} [{len(citations) + 1}]")
        citations.append(_citation(source, "\n".join(lines)))
        if len(facts) == 3:
            break
    if not facts:
        return None, []
    return "\n\n".join(facts), citations


def answer_from_passages(query, candidates, *, subject=None):
    terms = set(BM25Index.tokenize(query)) - STOP_WORDS
    if not terms:
        return None, []
    required = min(len(terms), max(2, (2 * len(terms) + 2) // 3))
    matches = []
    for candidate in candidates:
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n+", candidate["text"]):
            sentence = sentence.strip()
            if subject and _matches_name_heading(sentence, _normalize(subject)):
                continue
            words = set(BM25Index.tokenize(sentence)) - STOP_WORDS
            hits = len(terms & words)
            if hits >= required and words - terms:
                matches.append((hits, candidate, sentence))
    matches.sort(key=lambda item: item[0], reverse=True)
    citations = []
    seen = set()
    for _, candidate, sentence in matches:
        if sentence in seen:
            continue
        seen.add(sentence)
        citations.append(_citation(candidate, sentence))
        if len(citations) == 3:
            break
    if not citations:
        return None, []
    direct = "\n\n".join(f"{item['excerpt']} [{idx}]" for idx, item in enumerate(citations, start=1))
    return direct, citations
