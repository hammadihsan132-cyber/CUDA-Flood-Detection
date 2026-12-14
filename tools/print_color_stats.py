
import csv
from pathlib import Path

file_path = Path("results/water_color_analysis.csv")

with open(file_path, "r", newline="", encoding="utf-8-sig") as file:
    rows = list(csv.DictReader(file))

print("\n===== WATER COLOUR STATISTICS =====")
print("=" * 80)

for r in rows:
    print(f"\nIMAGE: {r['Image']}")

    print("WATER:")
    print(
        f"  Hue:        {r['Water_H_P10']} / "
        f"{r['Water_H_P50']} / {r['Water_H_P90']}"
    )
    print(
        f"  Saturation: {r['Water_S_P10']} / "
        f"{r['Water_S_P50']} / {r['Water_S_P90']}"
    )
    print(
        f"  Brightness: {r['Water_V_P10']} / "
        f"{r['Water_V_P50']} / {r['Water_V_P90']}"
    )

    print("NON-WATER MEDIAN:")
    print(
        f"  H={r['Nonwater_H_P50']}, "
        f"S={r['Nonwater_S_P50']}, "
        f"V={r['Nonwater_V_P50']}"
    )

print("\nAnalysis completed.")
