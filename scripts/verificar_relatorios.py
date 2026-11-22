"""Compila as três metas em pastas isoladas e verifica sete páginas de corpo na Meta 3."""
import re
import subprocess
from pathlib import Path

from pypdf import PdfReader


def main():
    root = Path(__file__).resolve().parents[1] / "relatorio"
    for meta in (1, 2, 3):
        out = root / "build" / f"meta{meta}"
        out.mkdir(parents=True, exist_ok=True)
        name = f"verificacao-meta{meta}"
        # Remove the PDF from any previous run so pdflatex does not pause
        # for interactive confirmation when rewriting an existing file.
        prev_pdf = out / f"{name}.pdf"
        if prev_pdf.exists():
            prev_pdf.unlink()
        tex = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "-file-line-error",
               f"-output-directory={out}", f"-jobname={name}", rf"\def\metaSelecionada{{{meta}}}\input{{main.tex}}"]
        commands = [tex, ["biber", "--input-directory", str(out), "--output-directory", str(out), name], tex, tex]
        with (out / "compilacao.log").open("w", encoding="utf-8") as log:
            for command in commands:
                result = subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, timeout=300)
                if result.returncode:
                    raise RuntimeError(f"Falha na Meta {meta}; consultar {out / 'compilacao.log'}")
        text = (out / f"{name}.log").read_text(encoding="utf-8", errors="replace")
        if "There were undefined references" in text or "Please (re)run Biber" in text:
            raise RuntimeError(f"Referências por resolver na Meta {meta}.")
        pages = len(PdfReader(out / f"{name}.pdf").pages)
        if meta == 3:
            body = int(re.search(r"META3-BODY-PAGES=(\d+)", text).group(1))
            if body > 7:
                raise RuntimeError(f"Meta 3 excede sete páginas de corpo: {body}.")
            print(f"Meta 3: {body} páginas de corpo, {pages} incluindo referências.")
        else:
            print(f"Meta {meta}: compilação concluída, {pages} páginas; PDF anterior preservado.")


if __name__ == "__main__":
    main()
