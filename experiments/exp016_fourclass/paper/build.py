#!/usr/bin/env python3
"""Assemble the manuscript with its reference list and render the submission .docx via pandoc.

    python build.py                              # manuscript_short.md -> Mapping_Scientific_Contribution_Types_short.docx
    python build.py manuscript_short_wave.md     # any variant -> named after its postfix
"""
import pathlib, re, shutil, subprocess, sys, zipfile
import pypandoc
from lxml import etree

HERE = pathlib.Path(__file__).resolve().parent
MS, REFS = "manuscript_short.md", "references_short.md"
OUT_NAME = "Mapping_Scientific_Contribution_Types_short.docx"


W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def q(tag):
    return f"{{{W}}}{tag}"


def keep_with_next(p):
    """Ask Word to keep this paragraph on the same page as the one after it, unsplit."""
    pPr = p.find(q("pPr"))
    if pPr is None:
        pPr = etree.Element(q("pPr"))
        p.insert(0, pPr)
    at = 1 if pPr.find(q("pStyle")) is not None else 0
    for i, tag in enumerate(("keepLines", "keepNext")):          # inserted in reverse order
        if pPr.find(q(tag)) is None:
            pPr.insert(at, etree.Element(q(tag)))


def _rezip(docx: pathlib.Path, blobs: dict):
    tmp = docx.with_suffix(".tmp.docx")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in blobs.items():
            z.writestr(name, data)
    shutil.move(tmp, docx)


# children of w:pPr that must come after w:jc in schema order
_AFTER_JC = {"textDirection", "textAlignment", "textboxTightWrap", "outlineLvl", "divId", "cnfStyle",
             "rPr", "sectPr", "pPrChange"}


def _set_jc(pPr, val):
    jc = pPr.find(q("jc"))
    if jc is None:
        jc = etree.Element(q("jc"))
        nxt = next((c for c in pPr if etree.QName(c).localname in _AFTER_JC), None)
        if nxt is not None:
            nxt.addprevious(jc)
        else:
            pPr.append(jc)
    jc.set(q("val"), val)


def justify_text(docx: pathlib.Path):
    """Body text justified, as journals set it; table cells stay ragged unless a column says otherwise.

    Done on the styles (Body Text, and through it First Paragraph and list items; Image Caption), so
    every paragraph that inherits them follows. Table cells use the Compact style, which inherits from
    Body Text, so a cell with no alignment of its own is pinned to the left in document.xml.
    """
    with zipfile.ZipFile(docx) as z:
        blobs = {n: z.read(n) for n in z.namelist()}
    styles = etree.fromstring(blobs["word/styles.xml"])
    n_styles = 0
    for st in styles.findall(q("style")):
        if st.get(q("styleId")) in ("BodyText", "ImageCaption"):
            pPr = st.find(q("pPr"))
            if pPr is None:
                pPr = etree.Element(q("pPr"))
                rPr = st.find(q("rPr"))
                rPr.addprevious(pPr) if rPr is not None else st.append(pPr)
            _set_jc(pPr, "both")
            n_styles += 1
    doc = etree.fromstring(blobs["word/document.xml"])
    n_cells = 0
    for p in doc.iter(q("p")):
        if next(p.iterancestors(q("tc")), None) is None:
            continue
        pPr = p.find(q("pPr"))
        if pPr is None:
            pPr = etree.Element(q("pPr"))
            p.insert(0, pPr)
        if pPr.find(q("jc")) is None:
            _set_jc(pPr, "left")
            n_cells += 1
    blobs["word/styles.xml"] = etree.tostring(styles, xml_declaration=True, encoding="UTF-8", standalone=True)
    blobs["word/document.xml"] = etree.tostring(doc, xml_declaration=True, encoding="UTF-8", standalone=True)
    _rezip(docx, blobs)
    return n_styles, n_cells


def keep_blocks_together(docx: pathlib.Path):
    """No table split across pages, no caption stranded from its table or figure.

    Word decides page breaks itself, so this has to be said in the file: cantSplit on every row,
    keep-with-next on every row but the last, on the caption paragraph before a table, and on the
    paragraph that holds a figure. Run on every build; markdown cannot express any of it.
    """
    with zipfile.ZipFile(docx) as z:
        blobs = {n: z.read(n) for n in z.namelist()}
    root = etree.fromstring(blobs["word/document.xml"])
    body = root.find(q("body"))
    kids = list(body)
    n_tbl = n_fig = 0
    for i, el in enumerate(kids):
        if el.tag == q("tbl"):
            n_tbl += 1
            if i and kids[i - 1].tag == q("p"):
                keep_with_next(kids[i - 1])
            rows = el.findall(q("tr"))
            for r, tr in enumerate(rows):
                trPr = tr.find(q("trPr"))
                if trPr is None:
                    trPr = etree.Element(q("trPr"))
                    tr.insert(0, trPr)
                if trPr.find(q("cantSplit")) is None:
                    trPr.insert(0, etree.Element(q("cantSplit")))
                if r < len(rows) - 1:
                    for p in tr.iter(q("p")):
                        keep_with_next(p)
        elif el.tag == q("p") and el.find(f".//{q('drawing')}") is not None:
            n_fig += 1
            keep_with_next(el)
    blobs["word/document.xml"] = etree.tostring(root, xml_declaration=True,
                                                encoding="UTF-8", standalone=True)
    _rezip(docx, blobs)
    return n_tbl, n_fig


def main():
    ms_name = sys.argv[1] if len(sys.argv) > 1 else MS
    out_name = OUT_NAME
    if ms_name != MS:                                          # manuscript_short_wave.md -> ..._wave.docx
        postfix = pathlib.Path(ms_name).stem.replace("manuscript_short", "")
        out_name = OUT_NAME.replace("_short.docx", f"_short{postfix}.docx")
    OUT = HERE / out_name
    ms = re.sub(r"^---\n.*?\n---\n", "", (HERE / ms_name).read_text(), flags=re.S)
    full = ms.rstrip() + "\n\n" + (HERE / REFS).read_text()
    bad = [(i, hex(ord(c))) for i, c in enumerate(full) if ord(c) < 32 and c not in "\n\t"]
    if bad:
        raise SystemExit(f"refusing to build: {len(bad)} control characters in the source, "
                         f"first at offset {bad[0][0]} ({bad[0][1]}). Word rejects such a .docx.")
    tmp = HERE / "_full_short.md"
    tmp.write_text(full)
    r = subprocess.run([pypandoc.get_pandoc_path(), tmp.name, "-o", OUT.name,
                        "--reference-doc=reference.docx", "--resource-path=.", "--dpi=300",
                        "--from", "markdown+tex_math_dollars+pipe_tables"],
                       cwd=HERE, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr)
    n_tbl, n_fig = keep_blocks_together(OUT)
    justify_text(OUT)
    print(f"{OUT.name}: {OUT.stat().st_size // 1024} KB, {len(full.split()):,} words, "
          f"{n_tbl} tables and {n_fig} figures pinned against page breaks, body text justified")


if __name__ == "__main__":
    main()
