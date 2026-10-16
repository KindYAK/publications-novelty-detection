#!/usr/bin/env python3
"""Build the Scientometrics submission package in this folder:

    Who_Started_the_Wave_Scientometrics.docx   main manuscript, APA author-year via citeproc
    ESM_1.docx / ESM_1.pdf                     Online Resource 1 (Springer wants text supplements as PDF)
    Who_Started_the_Wave_Scientometrics.pdf    a typeset preview for page counting only (typst), not for submission

    python scientometrics/convert.py && python scientometrics/edit.py && python scientometrics/build_scientometrics.py
"""
import pathlib, re, subprocess, sys
import pypandoc
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

HERE = pathlib.Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER))
from build import keep_blocks_together, justify_text  # noqa: E402  (page breaks; justified body text)

MAIN_MD, ESM_MD = "manuscript_scientometrics.md", "online_resource_1.md"
OUT_MAIN, OUT_ESM = "Who_Started_the_Wave_Scientometrics.docx", "ESM_1.docx"
CITE = ["--citeproc", f"--csl={HERE / 'apa.csl'}", f"--bibliography={HERE / 'refs.json'}"]
FROM = "markdown+tex_math_dollars+pipe_tables"


def pandoc(src, out, extra):
    r = subprocess.run([pypandoc.get_pandoc_path(), src, "-o", out, "--resource-path=.:..", "--from", FROM, *extra],
                       cwd=HERE, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr)
    for line in r.stderr.splitlines():          # citeproc warnings: a key with no reference, etc.
        print("  pandoc:", line)


def page_numbers(path):
    """Springer: 'use the automatic page numbering function to number the pages'."""
    doc = Document(path)
    for sec in doc.sections:
        p = sec.footer.paragraphs[0] if sec.footer.paragraphs else sec.footer.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fld = OxmlElement("w:fldSimple")
        fld.set(qn("w:instr"), "PAGE")
        r = OxmlElement("w:r")
        t = OxmlElement("w:t")
        t.text = "1"
        r.append(t)
        fld.append(r)
        p._p.append(fld)
    doc.save(path)


LEAKS = ("*", "$", "\\", "`", "[@", "{#", ":::")


def check_no_markup(path, skip_until=None):
    """Fail the build if markdown syntax survived into the Word text (e.g. nested emphasis that pandoc
    could not parse). The title page is skipped up to `skip_until`: its asterisk marks the corresponding author."""
    doc = Document(path)
    paras = [p.text for p in doc.paragraphs]
    if skip_until is not None:
        paras = paras[paras.index(skip_until):]
    texts = paras + [c.text for t in doc.tables for r in t.rows for c in r.cells]
    bad = [x for x in texts if any(s in x for s in LEAKS)]
    if bad:
        raise SystemExit(f"{path.name}: markdown left in the text: " + " | ".join(b[:80] for b in bad))


def main():
    for md in (MAIN_MD, ESM_MD):
        txt = (HERE / md).read_text()
        bad = [c for c in txt if ord(c) < 32 and c not in "\n\t"]
        assert not bad, f"{md}: {len(bad)} control characters"
    pandoc(MAIN_MD, OUT_MAIN, ["--reference-doc=../reference.docx", "--dpi=300", *CITE])
    n_tbl, n_fig = keep_blocks_together(HERE / OUT_MAIN)
    justify_text(HERE / OUT_MAIN)
    page_numbers(HERE / OUT_MAIN)
    check_no_markup(HERE / OUT_MAIN, skip_until="Abstract")
    words = len((HERE / MAIN_MD).read_text().split())
    print(f"{OUT_MAIN}: {(HERE / OUT_MAIN).stat().st_size // 1024} KB, {words:,} source words, "
          f"{n_tbl} tables and {n_fig} figures pinned against page breaks, body text justified, page numbers in the footer")

    pandoc(ESM_MD, OUT_ESM, ["--reference-doc=../reference.docx", *CITE])
    keep_blocks_together(HERE / OUT_ESM)
    justify_text(HERE / OUT_ESM)
    page_numbers(HERE / OUT_ESM)
    check_no_markup(HERE / OUT_ESM)
    print(f"{OUT_ESM}: {(HERE / OUT_ESM).stat().st_size // 1024} KB")

    pandoc("cover_letter.md", "Cover_letter.docx", ["--reference-doc=../reference.docx"])
    justify_text(HERE / "Cover_letter.docx")
    check_no_markup(HERE / "Cover_letter.docx")
    print("Cover_letter.docx: built from cover_letter.md")

    try:
        import typst
    except ImportError:
        print("typst not installed: no PDFs (pip install typst)")
        return
    for md, pdf in ((ESM_MD, "ESM_1.pdf"), (MAIN_MD, "Who_Started_the_Wave_Scientometrics.pdf")):
        typ = HERE / (pathlib.Path(md).stem + ".typ")
        pandoc(md, typ.name, [*CITE, "--to=typst", "--standalone"])
        typ.write_text(typ.read_text().replace('image("fig/', 'image("../fig/'))   # images live in ../fig
        typst.compile(str(typ), output=str(HERE / pdf), root=str(PAPER))
        pages = typst.compile(str(typ), format="png", ppi=8, root=str(PAPER))
        n_pages = len(pages) if isinstance(pages, list) else 1
        print(f"{pdf}: {(HERE / pdf).stat().st_size // 1024} KB, about {n_pages} pages (typst preview)")


if __name__ == "__main__":
    main()
