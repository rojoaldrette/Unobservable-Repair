"""Convierte la tesis (article) a book: \\section -> \\chapter, \\subsection -> \\section, etc.

Uso (desde la raíz del repo):
    python -u claude/scripts/a_book.py

Genera (y sobrescribe) en claude/tex/:
    tesis_book.tex               <- docs/tex/tesis.tex
    tesis_correcciones_book.tex  <- claude/tex/tesis_correcciones.tex

tesis_book.tex encuentra figuras, tablas y referencias.bib tanto si se compila en
claude/tex/ como si se copia a docs/tex/ (usa \\input@path, \\graphicspath y \\IfFileExists).
OJO: si ya editaste un *_book.tex a mano, volver a correr este script lo sobrescribe.
"""
import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
TEX = RAIZ / "claude/tex"

CLASE = r"\documentclass[11pt,letterpaper,oneside,openany]{book}"

RUTAS_TESIS = r"""% --- rutas: funciona en docs/tex/ y en claude/tex/ ---
% (el .bib se elige ANTES de \input@path, porque \IfFileExists también busca ahí)
\IfFileExists{referencias.bib}{\addbibresource{referencias.bib}}{\addbibresource{../../docs/tex/referencias.bib}}
\makeatletter
\def\input@path{{./}{../../docs/tex/}}
\makeatother
\graphicspath{{./}{../../docs/tex/}}"""


def niveles(t):
    """Baja un nivel cada encabezado. Primero los más profundos, con marcas para no encadenar."""
    for viejo, marca in [("subsubsection", "@@SUB@@"), ("subsection", "@@SEC@@"), ("section", "@@CHA@@")]:
        t = re.sub(r"\\" + viejo + r"(\*?)\{", "\\\\" + marca + r"\1{", t)
    return (t.replace("@@SUB@@", "subsection").replace("@@SEC@@", "section")
             .replace("@@CHA@@", "chapter"))


def resumen(t):
    """book no tiene abstract: va como capítulo sin número en el frontmatter."""
    return (t.replace(r"\begin{abstract}", "\\chapter*{Resumen}\n\\addcontentsline{toc}{chapter}{Resumen}")
             .replace(r"\end{abstract}", "\n\\tableofcontents\n\\mainmatter"))


def comun(t):
    t = re.sub(r"\\documentclass(\[[^\]]*\])?\{article\}", lambda m: CLASE, t, count=1)
    t = niveles(t)
    t = t.replace(r"\maketitle", "\\frontmatter\n\\maketitle", 1)
    if r"\begin{abstract}" in t:
        t = resumen(t)
    else:
        t = t.replace(r"\frontmatter" + "\n" + r"\maketitle",
                      "\\frontmatter\n\\maketitle\n\\tableofcontents\n\\mainmatter", 1)
    t = t.replace(r"\numberwithin{equation}{section}", r"\numberwithin{equation}{chapter}")
    t = re.sub(r"\\printbibliography\[([^\]]*)\]",
               lambda m: r"\printbibliography[" + m.group(1) +
               ("" if "heading" in m.group(1) else ",heading=bibintoc") + "]", t)
    t = t.replace(r"\printbibliography" + "\n", r"\printbibliography[heading=bibintoc]" + "\n")
    return t


def tesis():
    t = (RAIZ / "docs/tex/tesis.tex").read_text(encoding="utf-8")
    t = re.sub(r"\\addbibresource\{referencias\.bib\}[^\n]*", lambda m: RUTAS_TESIS, t, count=1)
    t = comun(t)
    (TEX / "tesis_book.tex").write_text(t, encoding="utf-8")


def correcciones():
    t = (TEX / "tesis_correcciones.tex").read_text(encoding="utf-8")
    t = comun(t)
    # los encabezados de página de book pasan el título por \MakeUppercase: \color{red} -> {RED}
    t = t.replace(r"\newcommand{\corr}", "\\colorlet{RED}{red}\n\\newcommand{\\corr}", 1)
    (TEX / "tesis_correcciones_book.tex").write_text(t, encoding="utf-8")


if __name__ == "__main__":
    TEX.mkdir(exist_ok=True)
    tesis()
    correcciones()
    print("listo:", TEX / "tesis_book.tex", "|", TEX / "tesis_correcciones_book.tex")
