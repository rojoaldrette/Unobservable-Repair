"""Cuenta subtipos de anotaciones en todos los objetos del PDF (incluye huérfanas)."""
import re, sys, collections
sys.path.insert(0, __file__.rsplit("\\", 1)[0].rsplit("/", 1)[0])
from leer_comentarios_pdf import leer_objetos, leer_string
data = open(sys.argv[1], "rb").read()
objs = leer_objetos(data)
c = collections.Counter()
for n, b in objs.items():
    if re.search(rb"/Type\s*/Annot\b", b) or re.search(rb"/Subtype\s*/(FreeText|Text|Highlight|Ink|StrikeOut|Caret|Square|Line|Squiggly|Underline)\b", b):
        t = re.search(rb"/Subtype\s*/(\w+)", b).group(1).decode()
        c[t] += 1
        if t == "FreeText":
            sys.stdout.reconfigure(encoding="utf-8")
            print(n, leer_string(b, b"/Contents"), re.search(rb"/P\s+(\d+)", b))
print(c)
