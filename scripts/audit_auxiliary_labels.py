
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kidney.data import parse_label
from kidney.config import BOX_CLASSES


# Use the team's frozen fold assignments
folds = pd.read_csv(
    ROOT / "results/eda/folds_master.csv"
)

rows = []

for row in folds.itertuples(index=False):
    label_path = (
        ROOT / "bbdd_kidney/labels"
        / Path(row.filename).with_suffix(".txt").name
    )

    if not label_path.exists():
        raise FileNotFoundError(label_path)

    label = parse_label(label_path)

    lesion_classes = sorted({
        int(box[4]) for box in label.boxes
    })

    rows.append({
        "filename": row.filename,
        "fold": int(row.fold),
        "diagnosis": int(label.diagnosis),
        "view": int(label.view),
        "pcd": int(label.pcd),
        "hc": int(label.hc),
        "n_boxes": len(label.boxes),
        "lesion_classes": lesion_classes,
        "has_subtype": bool(
            lesion_classes or label.pcd or label.hc
        ),
    })

df = pd.DataFrame(rows)

assert len(df) == 1985
assert df["filename"].is_unique

print("\nDATASET SUMMARY")
print("=" * 50)
print("Total images:", len(df))
print("Healthy:", (df.diagnosis == 0).sum())
print("Pathological:", (df.diagnosis == 1).sum())

positive = df[df.diagnosis == 1].copy()

missing = (~positive.has_subtype).sum()
missing_pct = 100 * missing / len(positive)

print("\nAUXILIARY LABEL COMPLETENESS")
print("=" * 50)
print("Positive images:", len(positive))
print("Without subtype indicators:", missing)
print(f"Missingness: {missing_pct:.2f}%")

print("\nPATHOLOGY FLAGS")
print("=" * 50)
print("PCD-positive images:", int(df.pcd.sum()))
print("HC-positive images:", int(df.hc.sum()))
print(
    "Positive images with lesion boxes:",
    int((positive.n_boxes > 0).sum())
)

print("\nLESION CLASSES BY OUTER FOLD")
print("=" * 50)

class_rows = []

for class_id in sorted(BOX_CLASSES):
    counts = []

    for fold in sorted(df.fold.unique()):
        fold_df = positive[positive.fold == fold]
        count = sum(
            class_id in classes
            for classes in fold_df.lesion_classes
        )
        counts.append(count)

    class_rows.append({
        "class_id": class_id,
        "class_name": BOX_CLASSES[class_id],
        "total_images": sum(counts),
        **{
            f"fold_{fold}": count
            for fold, count in zip(
                sorted(df.fold.unique()), counts
            )
        },
    })

class_table = pd.DataFrame(class_rows)
print(class_table.to_string(index=False))

print("\nRARE CLASSES")
print("=" * 50)

fold_columns = [
    c for c in class_table.columns
    if c.startswith("fold_")
]

rare = class_table[
    (class_table[fold_columns] <= 3).any(axis=1)
]

print(
    rare.to_string(index=False)
    if not rare.empty
    else "No classes have 3 or fewer images in a fold."
)

print("\nPRELIMINARY GATE 1")
print("=" * 50)

if missing_pct > 40:
    print("NO-GO candidate: more than 40% missing subtype indicators.")
elif missing_pct > 30:
    print("CAUTION: missingness is between 30% and 40%.")
else:
    print("PASS on missingness alone.")

if not rare.empty:
    print("WARNING: Some lesion classes are very sparse by fold.")

print(
    "\nThis is a preliminary audit, not a final GO decision."
)
print(
    "Next: verify annotation definitions, label noise,"
    " and location-label availability."
)




print("\nANNOTATION COVERAGE BREAKDOWN")
print("=" * 50)

positive = df[df.diagnosis == 1].copy()

positive["has_box"] = positive.n_boxes > 0
positive["has_flag"] = (positive.pcd > 0) | (positive.hc > 0)

print(pd.crosstab(
    positive.has_box,
    positive.has_flag,
    rownames=["Has lesion box"],
    colnames=["Has PCD/HC flag"]
))

print("\nBY OUTER FOLD")
print(
    positive.groupby("fold").agg(
        total_positive=("filename", "size"),
        with_boxes=("has_box", "sum"),
        with_flags=("has_flag", "sum")
    )
)

print("\nPOSITIVE IMAGES WITH NEITHER INDICATOR")
print(
    positive.loc[
        ~positive.has_box & ~positive.has_flag,
        "filename"
    ].head(20).to_list()
)


print("\nFLAG AND LESION CLASS RELATIONSHIPS")
print("=" * 50)

for flag in ["pcd", "hc"]:
    flagged = positive[positive[flag] == 1]

    print(f"\n{flag.upper()} flag")
    print("Flag-positive images:", len(flagged))
    print("Without lesion boxes:", int((flagged.n_boxes == 0).sum()))

    counts = []

    for class_id in sorted(BOX_CLASSES):
        count = sum(
            class_id in classes
            for classes in flagged.lesion_classes
        )

        counts.append({
            "class": BOX_CLASSES[class_id],
            "images_with_flag_and_class": count
        })

    print(pd.DataFrame(counts).to_string(index=False))


    print("\nGLOBAL FLAG CONSISTENCY")
print("=" * 50)

print("\nPCD vs diagnosis:")
print(pd.crosstab(df.diagnosis, df.pcd))

print("\nHC vs diagnosis:")
print(pd.crosstab(df.diagnosis, df.hc))

print("\nPCD and HC combinations among pathological images:")
print(
    positive.groupby(["pcd", "hc"])
    .size()
    .rename("n_images")
    .reset_index()
    .to_string(index=False)
)

print("\nFLAG COUNTS BY FOLD")
print(
    positive.groupby("fold")[["pcd", "hc"]]
    .sum()
    .to_string()
)