from pathlib import Path
import fitz
import csv

PDF_DIR = Path("data/raw/papers")
REPORT_DIR = Path("data/metadata")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

pdf_files = list(PDF_DIR.rglob("*.pdf"))

results = []

print(f"\nFound {len(pdf_files)} PDF files.\n")

for index, pdf_path in enumerate(pdf_files, 1):
    try:
        with fitz.open(pdf_path) as doc:
            pages = len(doc)
            text_chars = sum(len(page.get_text()) for page in doc)
            encrypted = doc.is_encrypted

            status = "VALID" if pages > 0 and not encrypted else "CHECK"

            results.append({
                "file": str(pdf_path),
                "status": status,
                "pages": pages,
                "text_chars": text_chars,
                "error": ""
            })

    except Exception as e:
        results.append({
            "file": str(pdf_path),
            "status": "INVALID",
            "pages": 0,
            "text_chars": 0,
            "error": str(e)
        })

    if index % 10 == 0 or index == len(pdf_files):
        print(f"Checked {index}/{len(pdf_files)}")

report_path = REPORT_DIR / "pdf_validation_report.csv"

with open(report_path, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["file", "status", "pages", "text_chars", "error"]
    )
    writer.writeheader()
    writer.writerows(results)

valid = sum(r["status"] == "VALID" for r in results)
invalid = sum(r["status"] == "INVALID" for r in results)
check = sum(r["status"] == "CHECK" for r in results)
with_text = sum(r["text_chars"] > 0 for r in results)
without_text = sum(r["text_chars"] == 0 for r in results)

print("\n========== PDF VALIDATION SUMMARY ==========")
print(f"Total PDF files : {len(pdf_files)}")
print(f"Valid           : {valid}")
print(f"Invalid         : {invalid}")
print(f"Needs checking  : {check}")
print(f"With text       : {with_text}")
print(f"Without text    : {without_text}")
print(f"\nReport saved to: {report_path}")
