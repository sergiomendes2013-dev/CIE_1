"""Extract national monthly production, not demand, from USDA's July 2026 release."""
import calendar
import csv
from pathlib import Path

root = Path(__file__).resolve().parent
text = (root / "dary0726.txt").read_text()
rows = []
for label in ("Ice cream, regular hard", "Ice cream, lowfat total"):
    start = next(i for i, line in enumerate(text.splitlines())
                 if line.startswith(label) and ":" in line)
    lines = text.splitlines()[start + 1:start + 13]
    assert len(lines) == 12
    for month, line in enumerate(lines, 1):
        assert line.strip().startswith(calendar.month_name[month])
        cells = line.split(":", 1)[1].split()
        years = (2025, 2026) if month <= 5 else (2025,)
        for idx, year in enumerate(years):
            rows.append(dict(month=f"{year}-{month:02d}", product=label,
                             production_1000_gallons=int(cells[idx].replace(",", "")),
                             geography="United States", measure="production",
                             release_date="2026-07-02",
                             source_url="https://esmis.nal.usda.gov/sites/default/release-files/795968/dary0726.txt"))
assert len(rows) == 34
assert sum(r["production_1000_gallons"] for r in rows
           if r["product"] == "Ice cream, regular hard" and r["month"].startswith("2025")) == 722082
assert sum(r["production_1000_gallons"] for r in rows
           if r["product"] == "Ice cream, lowfat total" and r["month"].startswith("2025")) == 380879
assert len({(r["month"], r["product"]) for r in rows}) == 34
out = root / "USDA_Ice_Cream_Monthly_Production.csv"
with out.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda r: (r["product"], r["month"])))
print(f"Extracted and checked {len(rows)} monthly production observations: {out.name}")
