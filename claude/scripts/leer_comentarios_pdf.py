"""Extrae los comentarios (anotaciones) de un PDF sin dependencias externas.

Uso: python -u claude/scripts/leer_comentarios_pdf.py "ruta.pdf" [salida.md]

Parsea objetos sueltos y object streams (FlateDecode), recorre el árbol de
páginas y, para cada página, lista sus /Annots con tipo, autor, texto
comentado (si lo hay vía pdftotext no; solo /Contents) y posición.
"""
import re
import sys
import zlib

OBJ_RE = re.compile(rb"(\d+)\s+(\d+)\s+obj\b(.*?)endobj", re.S)
REF_RE = re.compile(rb"(\d+)\s+0\s+R")

# El pdftotext de mingw es xpdf (sin -bbox); el de texlive es poppler.
import os
import shutil
_POPPLER = r"C:\texlive\2026\bin\windows\pdftotext.exe"
PDFTOTEXT = _POPPLER if os.path.exists(_POPPLER) else shutil.which("pdftotext")


def leer_objetos(data):
    objs = {}
    for m in OBJ_RE.finditer(data):
        objs[int(m.group(1))] = m.group(3)
    # object streams
    for num, body in list(objs.items()):
        if b"/ObjStm" not in body[:400]:
            continue
        cuerpo = extraer_stream(body)
        if cuerpo is None:
            continue
        n = int(re.search(rb"/N\s+(\d+)", body).group(1))
        first = int(re.search(rb"/First\s+(\d+)", body).group(1))
        cab = cuerpo[:first].split()
        pares = [(int(cab[2 * i]), int(cab[2 * i + 1])) for i in range(n)]
        for i, (onum, off) in enumerate(pares):
            fin = pares[i + 1][1] if i + 1 < n else len(cuerpo) - first
            objs.setdefault(onum, cuerpo[first + off:first + fin])
    return objs


def extraer_stream(body):
    m = re.search(rb"stream\r?\n", body)
    if not m:
        return None
    raw = body[m.end():]
    raw = raw[: raw.rfind(b"endstream")]
    if b"/FlateDecode" in body[: m.start()]:
        try:
            return zlib.decompress(raw)
        except zlib.error:
            try:
                return zlib.decompressobj().decompress(raw)
            except zlib.error:
                return None
    return raw


def leer_string(body, clave):
    """Devuelve el valor de /clave como texto (literal (...) o hex <...>)."""
    i = body.find(clave)
    while i != -1:
        j = i + len(clave)
        if j < len(body) and body[j:j + 1] not in b" ()<[/\r\n\t":
            i = body.find(clave, j)
            continue
        while j < len(body) and body[j:j + 1] in b" \r\n\t":
            j += 1
        if body[j:j + 1] == b"(":
            return decodificar(parse_literal(body, j))
        if body[j:j + 1] == b"<" and body[j + 1:j + 2] != b"<":
            k = body.find(b">", j)
            hx = re.sub(rb"\s", b"", body[j + 1:k])
            if len(hx) % 2:
                hx += b"0"
            return decodificar(bytes.fromhex(hx.decode()))
        return None
    return None


def parse_literal(body, j):
    out = bytearray()
    prof = 0
    k = j
    esc = {b"n": b"\n", b"r": b"\r", b"t": b"\t", b"b": b"\b", b"f": b"\f",
           b"(": b"(", b")": b")", b"\\": b"\\"}
    while k < len(body):
        c = body[k:k + 1]
        if c == b"\\":
            n = body[k + 1:k + 2]
            if n in esc:
                out += esc[n]
                k += 2
            elif n.isdigit():
                m = re.match(rb"[0-7]{1,3}", body[k + 1:k + 4])
                out.append(int(m.group(0), 8) & 0xFF)
                k += 1 + len(m.group(0))
            elif n in (b"\r", b"\n"):
                k += 2
                if n == b"\r" and body[k:k + 1] == b"\n":
                    k += 1
            else:
                k += 1
            continue
        if c == b"(":
            prof += 1
            if prof > 1:
                out += c
        elif c == b")":
            prof -= 1
            if prof == 0:
                break
            out += c
        else:
            out += c
        k += 1
    return bytes(out)


def decodificar(b):
    if b.startswith(b"\xfe\xff"):
        return b[2:].decode("utf-16-be", "replace")
    if b.startswith(b"\xef\xbb\xbf"):
        return b[3:].decode("utf-8", "replace")
    return b.decode("cp1252", "replace")


def resolver(objs, body, clave):
    """Valor de /clave: si es referencia, devuelve el cuerpo del objeto."""
    m = re.search(re.escape(clave) + rb"\s*(\d+)\s+0\s+R", body)
    if m:
        return objs.get(int(m.group(1)), b"")
    m = re.search(re.escape(clave) + rb"\s*\[(.*?)\]", body, re.S)
    return m.group(1) if m else b""


def paginas(objs):
    cat = next(b for b in objs.values() if re.search(rb"/Type\s*/Catalog", b))
    raiz = int(re.search(rb"/Pages\s+(\d+)\s+0\s+R", cat).group(1))
    orden = []

    def rec(n):
        b = objs[n]
        if re.search(rb"/Type\s*/Pages", b):
            kids = re.search(rb"/Kids\s*\[(.*?)\]", b, re.S).group(1)
            for r in REF_RE.findall(kids):
                rec(int(r))
        else:
            orden.append(n)

    rec(raiz)
    return orden


def palabras_bbox(ruta):
    """Palabras por página con coordenadas (origen arriba-izquierda) vía pdftotext -bbox."""
    import html
    import subprocess
    out = subprocess.run([PDFTOTEXT, "-bbox", ruta, "-"], capture_output=True).stdout
    out = out.decode("utf-8", "replace")
    pags = []
    for bloque in re.split(r"<page ", out)[1:]:
        alto = float(re.search(r'height="([\d.]+)"', bloque).group(1))
        ws = [(float(a), float(b), float(c), float(d), html.unescape(t))
              for a, b, c, d, t in re.findall(
                  r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">([^<]*)</word>',
                  bloque)]
        pags.append((alto, ws))
    return pags


def texto_marcado(a, pag):
    """Texto bajo las QuadPoints (o Rect) de una anotación."""
    if pag is None:
        return ""
    alto, ws = pag
    q = re.search(rb"/QuadPoints\s*\[([^\]]*)\]", a)
    cajas = []
    if q:
        v = [float(x) for x in q.group(1).split()]
        for i in range(0, len(v) - 7, 8):
            xs, ys = v[i:i + 8:2], v[i + 1:i + 8:2]
            cajas.append((min(xs), alto - max(ys), max(xs), alto - min(ys)))
    else:
        return ""
    sel = []
    for (x0, y0, x1, y1, t) in ws:
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if any(bx0 - 1 <= cx <= bx1 + 1 and by0 - 1 <= cy <= by1 + 1 for bx0, by0, bx1, by1 in cajas):
            sel.append(t)
    return " ".join(sel)


def main():
    ruta = sys.argv[1]
    data = open(ruta, "rb").read()
    objs = leer_objetos(data)
    try:
        bbox = palabras_bbox(ruta)
    except Exception:
        bbox = []
    lineas = []
    total = 0
    for p, pn in enumerate(paginas(objs), start=1):
        pag = bbox[p - 1] if p - 1 < len(bbox) else None
        annots = resolver(objs, objs[pn], b"/Annots")
        for r in REF_RE.findall(annots):
            a = objs.get(int(r), b"")
            tipo = re.search(rb"/Subtype\s*/(\w+)", a)
            tipo = tipo.group(1).decode() if tipo else "?"
            if tipo in ("Link", "Popup", "Widget"):
                continue
            txt = leer_string(a, b"/Contents")
            if not txt:
                rc = leer_string(a, b"/RC")
                txt = re.sub(r"<[^>]+>", "", rc) if rc else ""
            autor = leer_string(a, b"/T") or ""
            rect = re.search(rb"/Rect\s*\[([^\]]*)\]", a)
            y = ""
            if rect:
                v = [float(x) for x in rect.group(1).split()]
                y = f"y={v[3]:.0f}"
            total += 1
            marcado = texto_marcado(a, pag)
            cita = f"> {marcado}\n\n" if marcado else ""
            lineas.append(f"### p. {p} — {tipo} ({autor}) {y}\n\n{cita}{txt.strip()}\n")
    salida = f"# Comentarios de {ruta}\n\nTotal: {total}\n\n" + "\n".join(lineas)
    if len(sys.argv) > 2:
        open(sys.argv[2], "w", encoding="utf-8").write(salida)
        print(f"{total} comentarios -> {sys.argv[2]}")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(salida)


if __name__ == "__main__":
    main()
