import csv, sys
from collections import defaultdict
from pathlib import Path
import pydicom

root, out = Path(sys.argv[1]), sys.argv[2]
rows = []
studies = sorted(d for d in root.iterdir() if d.is_dir() and d.name.startswith("TCGA-"))
for i, study in enumerate(studies, 1):
    series = defaultdict(lambda: {"n": 0, "bytes": 0, "ds": None})
    for f in study.rglob("*"):
        if not f.is_file():
            continue
        try:
            d = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
        except Exception:
            continue
        s = series[str(getattr(d, "SeriesInstanceUID", "?"))]
        s["n"] += 1
        s["bytes"] += f.stat().st_size
        if s["ds"] is None:
            s["ds"] = d
    for uid, s in series.items():
        d = s["ds"]
        try:
            iop = [float(v) for v in d.ImageOrientationPatient]
            nz = round(abs(iop[0] * iop[4] - iop[1] * iop[3]), 3)
        except Exception:
            nz = ""
        rows.append({"study": study.name, "series_uid": uid,
                     "modality": getattr(d, "Modality", "?"),
                     "description": str(getattr(d, "SeriesDescription", "?")),
                     "n_images": s["n"], "size_mb": round(s["bytes"] / 1e6, 2),
                     "slice_thickness": getattr(d, "SliceThickness", "?"),
                     "image_type": "|".join(getattr(d, "ImageType", [])),
                     "study_date": str(getattr(d, "StudyDate", "-")),
                     "normal_z": nz})
    print(f"  {i}/{len(studies)} {study.name}", end="\r", flush=True)
with open(out, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"\n{len(rows)} series in {len(studies)} studies -> {out}")