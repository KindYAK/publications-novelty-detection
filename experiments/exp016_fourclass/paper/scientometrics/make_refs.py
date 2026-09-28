#!/usr/bin/env python3
"""Turn ../references_short.md (60 numbered entries) into CSL-JSON for citeproc, keyed r1..r60,
plus the two emergence references cited only in this version (r61, r62). Titles and journal names
are wrapped in nocase spans so the APA style prints them exactly as given."""
import json, pathlib, re

HERE = pathlib.Path(__file__).resolve().parent
txt = (HERE.parent / "references_short.md").read_text()
entries = re.findall(r"^(\d+)\. (.+)$", txt, flags=re.M)


def split_authors(auth):
    auth = auth.replace(", et al.", "").replace(" et al.", "")
    out = []
    for p in re.split(r"(?<=\.)\s*,\s*(?=[^,]+,\s*[A-Z])", auth):
        fam, giv = p.split(",", 1)
        out.append({"family": fam.strip(), "given": giv.strip()})
    return out


JOURNAL = re.compile(r"^(?P<title>.+?)\.\s(?P<cont>[A-Z][^,]+?),\s(?P<vol>\d+)(?:\((?P<iss>[\w-]+)\))?"
                     r"(?:,\s(?P<page>[\w\-–]+))?\.?$")
PROC = re.compile(r"^(?P<title>.+?)\.\s(?P<cont>.+?)(?:,\s(?:pp\.\s)?(?P<page>\d+[-–]\d+))?\.?$")
items = []
for n, e in entries:
    e = re.sub(r"\s\(corrigendum:[^)]*\)\)?", "", e)          # r28: APA does not list corrigenda
    m = re.match(r"^(.*?)\s\((\d{4})\)\.\s(.*)$", e)
    auth, year, rest = m.groups()
    mu = re.search(r"\s(https?://\S+)$", rest)
    url, rest = mu.group(1), rest[:mu.start()]
    it = {"id": f"r{n}", "author": split_authors(auth), "issued": {"date-parts": [[int(year)]]}}
    mj = JOURNAL.match(rest)
    if "arXiv:" in rest:
        mt = re.match(r"^(.*?)\.\s(arXiv:\S+)\.?$", rest)
        it.update({"type": "article", "title": mt.group(1), "publisher": "arXiv"})
    elif mj and not mj.group("cont").startswith("Proceedings"):
        it.update({"type": "article-journal", "title": mj.group("title"),
                   "container-title": mj.group("cont"), "volume": mj.group("vol")})
        if mj.group("iss"):
            it["issue"] = mj.group("iss")
        if mj.group("page"):
            it["page"] = mj.group("page").replace("-", "–")
    else:
        mp = PROC.match(rest)
        it.update({"type": "paper-conference", "title": mp.group("title"),
                   "container-title": mp.group("cont").rstrip(".")})
        if mp.group("page"):
            it["page"] = mp.group("page").replace("-", "–")
    if "doi.org/" in url:
        it["DOI"] = url.split("doi.org/")[1]
    else:
        it["URL"] = url
    items.append(it)
by = {i["id"]: i for i in items}
by["r4"].update({"container-title": "Profesional de la Información", "page": "e280207"})
by["r11"].update({"type": "article-journal",
                  "title": "Beyond citations: Measuring novel scientific ideas and their impact in publication text",
                  "container-title": "The Review of Economics and Statistics",
                  "status": "Advance online publication"})
by["r11"].pop("volume", None)
by["r53"]["DOI"] = "10.14778/3157794.3157797"
by["r53"].pop("URL", None)
KINNEY = ['Rodney Kinney', 'Chloe Anastasiades', 'Russell Authur', 'Iz Beltagy', 'Jonathan Bragg', 'Alexandra Buraczynski', 'Isabel Cachola', 'Stefan Candra', 'Yoganand Chandrasekhar', 'Arman Cohan', 'Miles Crawford', 'Doug Downey', 'Jason Dunkelberger', 'Oren Etzioni', 'Rob Evans', 'Sergey Feldman', 'Joseph Gorney', 'David Graham', 'Fangzhou Hu', 'Regan Huff', 'Daniel King', 'Sebastian Kohlmeier', 'Bailey Kuehl', 'Michael Langan', 'Daniel Lin', 'Haokun Liu', 'Kyle Lo', 'Jaron Lochner', 'Kelsey MacMillan', 'Tyler Murray', 'Chris Newell', 'Smita Rao', 'Shaurya Rohatgi', 'Paul Sayre', 'Zejiang Shen', 'Amanpreet Singh', 'Luca Soldaini', 'Shivashankar Subramanian', 'Amber Tanaka', 'Alex D. Wade', 'Linda Wagner', 'Lucy Lu Wang', 'Chris Wilhelm', 'Caroline Wu', 'Jiangjiang Yang', 'Angele Zamarron', 'Madeleine Van Zuylen', 'Daniel S. Weld']


def person(n):
    if n == "Madeleine Van Zuylen":
        return {"family": "Van Zuylen", "given": "M."}
    parts = n.split()
    return {"family": parts[-1], "given": " ".join(p[0] + "." for p in parts[:-1])}


by["r59"]["author"] = [person(n) for n in KINNEY]
by["r59"]["title"] = "The Semantic Scholar open data platform"
TITLES = {  # sentence case, as APA prints it
    "r2": "A dynamic network measure of technological change",
    "r38": "SPECTER: Document-level representation learning using citation-informed transformers",
    "r39": "Neighborhood contrastive learning for scientific document representations with citation embeddings",
    "r44": "Large language models are not fair evaluators",
    "r45": "LLMs instead of human judges? A large scale empirical study across 20 NLP evaluation tasks",
    "r47": "Can large language models provide useful feedback on research papers? A large-scale empirical analysis",
    "r49": "Can large language models transform computational social science?",
    "r50": "Quantifying memorization across neural language models",
    "r51": "Large language models struggle to learn long-tail knowledge",
    "r52": "When not to trust language models: Investigating effectiveness of parametric and non-parametric memories",
    "r53": "Snorkel: Rapid training data creation with weak supervision",
    "r54": "Reliability measurement without limits",
    "r56": "Identifying meaningful citations",
    "r57": "Structural scaffolds for citation intent classification in scientific publications",
    "r58": "Measuring the evolution of a scientific field through citation frames",
}
for k, t in TITLES.items():
    by[k]["title"] = t
items += [
    {"id": "r61", "type": "article-journal", "author": [{"family": "Small", "given": "H."}, {"family": "Boyack", "given": "K. W."}, {"family": "Klavans", "given": "R."}],
     "issued": {"date-parts": [[2014]]}, "title": "Identifying emerging topics in science and technology",
     "container-title": "Research Policy", "volume": "43", "issue": "8", "page": "1450–1467", "DOI": "10.1016/j.respol.2014.02.005"},
    {"id": "r62", "type": "article-journal", "author": [{"family": "Rotolo", "given": "D."}, {"family": "Hicks", "given": "D."}, {"family": "Martin", "given": "B. R."}],
     "issued": {"date-parts": [[2015]]}, "title": "What is an emerging technology?",
     "container-title": "Research Policy", "volume": "44", "issue": "10", "page": "1827–1843", "DOI": "10.1016/j.respol.2015.06.006"},
]
for it in items:
    it["title"] = '<span class="nocase">' + it["title"] + "</span>"
    if it.get("container-title"):
        it["container-title"] = '<span class="nocase">' + it["container-title"] + "</span>"
json.dump(items, open(HERE / "refs.json", "w"), indent=1, ensure_ascii=False)
print(len(items), "references written to refs.json")
