"""Read-only PDF QA: extract all pages, render with Poppler, build contact sheet."""
import argparse
import json
import re
import subprocess
from pathlib import Path
from pypdf import PdfReader
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdftoppm", required=True)
    args = parser.parse_args()
    evidence = Path(__file__).resolve().parent / "evidence"
    exports = evidence / "exports"
    rendered = evidence / "pdf-pages"
    rendered.mkdir(parents=True, exist_ok=True)
    checks, thumbs = [], []
    for pdf in sorted(exports.glob("*.pdf")):
        package = json.loads(pdf.with_suffix(".json").read_text(encoding="utf-8"))
        reader = PdfReader(pdf)
        text = "\n".join(page.extract_text() for page in reader.pages)
        records = [package["parent"], package["analysis"]] if package["parent"] else [package["analysis"]]
        for record in records:
            snapshot = record["snapshot"]
            assert record["id"] in text
            assert snapshot["model"]["id"] in text
            assert snapshot["model"]["contract_hash"] in text
            assert "Наблюдаемая SOFA (не вход модели): 0" in text
            for name in snapshot["input"]["values"]:
                assert "".join(name.split()) in "".join(text.split()), (pdf.name, name)
        assert "\ufffd" not in text and "\u25a0" not in text
        checks.append({"file": pdf.name, "pages": len(reader.pages), "all_feature_names": True, "reference_zero": True, "ids": True})
        subprocess.run([args.pdftoppm, "-scale-to", "1100", "-png", str(pdf), str(rendered / pdf.stem)], check=True, capture_output=True)
        for page in sorted(p for p in rendered.glob(pdf.stem + "-*.png") if re.fullmatch(re.escape(pdf.stem) + r"-\d+\.png", p.name)):
            im = Image.open(page).convert("RGB")
            im.thumbnail((360, 510))
            card = Image.new("RGB", (380, 545), "#deded9")
            card.paste(im, ((380-im.width)//2, 30))
            ImageDraw.Draw(card).text((10, 8), page.stem, fill="black")
            thumbs.append(card)
    columns = 3
    sheet = Image.new("RGB", (380*columns, 545*((len(thumbs)+columns-1)//columns)), "#deded9")
    for i, card in enumerate(thumbs):
        sheet.paste(card, ((i%columns)*380, (i//columns)*545))
    sheet.save(evidence / "pdf-contact-sheet.jpg", quality=90)
    (evidence / "pdf-audit.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
