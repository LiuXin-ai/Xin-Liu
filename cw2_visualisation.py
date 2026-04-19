import os
import re
import glob
import zipfile
import textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import squarify

ZIP_PATH = "OneDrive_2026-04-19.zip"
OUTPUT_IMAGE = "cw2_treemap_from_script.png"

def extract_zip(zip_path: str, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)
    return out_dir

def make_unique(columns):
    counts = {}
    out = []
    for col in columns:
        counts[col] = counts.get(col, 0) + 1
        out.append(col if counts[col] == 1 else f"{col}.{counts[col]}")
    return out

def year_label_from_filename(path: str) -> str:
    match = re.search(r"(\d{4})-(\d{2})", os.path.basename(path))
    return f"{match.group(1)}-{match.group(2)}" if match else os.path.basename(path)

def clean_code(code: str) -> str:
    return str(code).replace("‡", "").strip()

def chapter_group(code: str) -> str:
    code = clean_code(code)
    first = code[0]
    match = re.search(r"([A-Z])(\d{2})", code)
    number = int(match.group(2)) if match else None

    if first in ["A", "B"]:
        return "Infectious"
    if first == "C":
        return "Neoplasms"
    if first == "D":
        return "Neoplasms" if number is not None and number <= 48 else "Blood/Immune"
    if first == "E":
        return "Endocrine"
    if first == "F":
        return "Mental health"
    if first == "G":
        return "Nervous"
    if first == "H":
        return "Eye/Ear"
    if first == "I":
        return "Circulatory"
    if first == "J":
        return "Respiratory"
    if first == "K":
        return "Digestive"
    if first == "L":
        return "Skin"
    if first == "M":
        return "Musculoskeletal"
    if first == "N":
        return "Genitourinary"
    if first in ["O", "P"]:
        return "Pregnancy/Birth"
    if first == "Q":
        return "Congenital"
    if first == "R":
        return "Symptoms/Signs"
    if first in ["S", "T"]:
        return "Injury/Complications"
    if first == "U":
        return "COVID/Provisional"
    if first in ["V", "W", "X", "Y", "Z"]:
        return "Health factors"
    return "Other"

def parse_summary_sheet(path: str) -> pd.DataFrame:
    xl = pd.ExcelFile(path)
    sheet = [s for s in xl.sheet_names if "summary" in s.lower() and "primary" in s.lower()][0]
    raw = pd.read_excel(path, sheet_name=sheet, header=None)

    mask = raw.astype(str).apply(
        lambda col: col.str.contains("summary code and description", case=False, na=False)
    )
    header_row = np.where(mask.any(axis=1))[0][0]
    start_col = np.where(mask.iloc[header_row].to_numpy())[0][0]

    headers = raw.iloc[header_row, start_col:].tolist()
    data = raw.iloc[header_row + 2 :].copy().reset_index(drop=True)
    data = data.iloc[:, start_col : start_col + len(headers)]

    columns = ["code", "description"] + headers[2:]
    data.columns = make_unique(columns)
    data.loc[data["code"].isna() & data["description"].eq("Total"), "code"] = "Total"
    data = data.dropna(subset=["code"])

    for col in data.columns[2:]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    return data

def colour_for(value, cmap, norm):
    value = min(max(value, -75), 120)
    return cmap(norm(value))

def abbreviate(text: str, max_words: int = 4) -> str:
    words = str(text).split()
    return str(text) if len(words) <= max_words else " ".join(words[:max_words]) + "…"

def draw_wrapped(ax, x, y, w, h, text, area, color="#14202B"):
    if area > 170:
        fs = 9.2
        label = "\n".join(textwrap.wrap(text, width=18, break_long_words=False))
    elif area > 90:
        fs = 7.5
        label = "\n".join(textwrap.wrap(text, width=16, break_long_words=False))
    elif area > 48:
        fs = 6.4
        label = text
    else:
        return

    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs, color=color, clip_on=True)

def main():
    work_dir = os.path.abspath("cw2_work")
    if not os.path.exists(work_dir):
        extract_zip(ZIP_PATH, work_dir)

    xlsx_files = sorted(glob.glob(os.path.join(work_dir, "NHS Hospital Admissions", "*.xlsx")))
    data = {year_label_from_filename(path): parse_summary_sheet(path) for path in xlsx_files}

    pre = data["2019-20"][["code", "description", "Admissions"]].copy()
    post = data["2020-21"][["code", "description", "Admissions"]].copy()

    merged = pre.merge(post, on=["code", "description"], suffixes=("_19", "_20"))
    merged = merged[(merged["code"] != "Total") & merged["Admissions_19"].notna() & merged["Admissions_20"].notna()].copy()
    merged["pct_change"] = (merged["Admissions_20"] - merged["Admissions_19"]) / merged["Admissions_19"] * 100
    merged["abs_change"] = merged["Admissions_20"] - merged["Admissions_19"]
    merged["clean_code"] = merged["code"].map(clean_code)
    merged["chapter"] = merged["clean_code"].map(chapter_group)

    # Keep most of the burden plus strong outliers.
    merged["keep"] = (
        (merged["Admissions_19"] >= 25000)
        | (merged["abs_change"].abs() >= 30000)
        | (merged["clean_code"] == "U00-U49")
    )
    plot_df = merged[merged["keep"]].copy()
    plot_df = plot_df[plot_df["clean_code"] != "U00-U49"].copy()
    plot_df["label_desc"] = plot_df["description"].apply(lambda s: abbreviate(s, 4))

    cmap = LinearSegmentedColormap.from_list(
        "lockdown", ["#234B70", "#5E86B0", "#E3E4E8", "#F0CBBE", "#D97C62", "#B64242"]
    )
    norm = TwoSlopeNorm(vmin=-75, vcenter=0, vmax=120)

    highlight_codes = {"J20-J22", "M00-M25", "H25-H28", "Z30-Z39"}
    highlight_colour = "#D4A63A"

    fig = plt.figure(figsize=(16, 10), facecolor="#F7F7F5")
    fig.text(0.04, 0.955, "Lockdown shock across England’s hospital admissions",
             fontsize=23, fontweight="bold", color="#1B2B38")
    fig.text(0.04, 0.925, "Advanced visual design: hierarchical treemap of ICD-10 summary groups.",
             fontsize=12.5, color="#55616C")
    retained = plot_df["Admissions_19"].sum() / merged["Admissions_19"].sum() * 100
    fig.text(
        0.04,
        0.902,
        f"Area = 2019–20 admissions; colour = % change in 2020–21 vs 2019–20. "
        f"Only sizeable or strongly changing groups are shown, retaining {retained:.1f}% of pre-lockdown admissions.",
        fontsize=10.5,
        color="#6A747D",
    )

    ax = fig.add_axes([0.04, 0.11, 0.72, 0.77])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.invert_yaxis()

    chapter_sizes = plot_df.groupby("chapter")["Admissions_19"].sum().sort_values(ascending=False)
    chapter_rects = squarify.squarify(
        squarify.normalize_sizes(chapter_sizes.values, 100, 100), 0, 0, 100, 100
    )

    for chapter, rect in zip(chapter_sizes.index, chapter_rects):
        x, y, dx, dy = rect["x"], rect["y"], rect["dx"], rect["dy"]
        ax.add_patch(Rectangle((x, y), dx, dy, facecolor="#FFFFFF", edgecolor="#ECEAE4", linewidth=2))

        if dy > 6:
            ax.text(x + 0.7, y + 2.0, chapter, fontsize=11, fontweight="bold", color="#243342", va="center")
            header_h = 3.0
        else:
            header_h = 1.4

        chapter_df = plot_df[plot_df["chapter"] == chapter].sort_values("Admissions_19", ascending=False)
        pad = 0.7
        inner_x = x + pad
        inner_y = y + pad + header_h
        inner_dx = max(dx - 2 * pad, 0.2)
        inner_dy = max(dy - 2 * pad - header_h, 0.2)

        inner_rects = squarify.squarify(
            squarify.normalize_sizes(chapter_df["Admissions_19"], inner_dx, inner_dy),
            inner_x,
            inner_y,
            inner_dx,
            inner_dy,
        )

        for (_, row), r in zip(chapter_df.iterrows(), inner_rects):
            code = clean_code(row["code"])
            ax.add_patch(
                Rectangle(
                    (r["x"], r["y"]),
                    r["dx"],
                    r["dy"],
                    facecolor=colour_for(row["pct_change"], cmap, norm),
                    edgecolor="#F7F7F5",
                    linewidth=1.2,
                )
            )
            if code in highlight_codes:
                ax.add_patch(
                    Rectangle(
                        (r["x"] + 0.15, r["y"] + 0.15),
                        max(r["dx"] - 0.3, 0),
                        max(r["dy"] - 0.3, 0),
                        fill=False,
                        edgecolor=highlight_colour,
                        linewidth=2.2,
                    )
                )

            area = r["dx"] * r["dy"]
            if area > 85:
                draw_wrapped(ax, r["x"], r["y"], r["dx"], r["dy"], f"{code}\n{row['label_desc']}", area)
            elif area > 38:
                ax.text(r["x"] + r["dx"] / 2, r["y"] + r["dy"] / 2, code,
                        ha="center", va="center", fontsize=6.4, color="#0F1820", clip_on=True)

    cax = fig.add_axes([0.11, 0.065, 0.42, 0.024])
    cb = mpl.colorbar.ColorbarBase(cax, cmap=cmap, norm=norm, orientation="horizontal")
    cb.set_label("% change in admissions (2020–21 vs 2019–20); positive values capped at +120%", fontsize=10.5)
    cb.ax.tick_params(labelsize=9)

    axr = fig.add_axes([0.79, 0.10, 0.18, 0.80])
    axr.axis("off")
    axr.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.012,rounding_size=0.02",
                                 fc="#FFFFFF", ec="#E7E4DE", lw=1.2))
    axr.set_xlim(0, 1)
    axr.set_ylim(0, 1)
    axr.text(0.06, 0.95, "Unique observation", fontsize=17, fontweight="bold", color="#1B2B38", va="top")
    axr.text(0.06, 0.90, "The lockdown did not shrink hospital activity evenly.",
             fontsize=11.5, color="#2D3B47", va="top")
    axr.text(0.06, 0.83, "1  Pandemic outlier", fontsize=12.2, fontweight="bold", color="#7E2C2D")
    axr.add_patch(Rectangle((0.06, 0.745), 0.18, 0.06, facecolor=colour_for(120, cmap, norm), edgecolor="#E7E4DE"))
    axr.text(0.15, 0.775, "U00-U49", ha="center", va="center", fontsize=11, color="white", fontweight="bold")
    axr.text(0.28, 0.79, "13.7k → 253.7k\n(+1748%)", fontsize=10.7, color="#334250", va="center")

    sections = [
        ("2  Socially mixed respiratory categories collapsed",
         "The darkest blue blocks are J20–J22 acute lower respiratory infections (−70.4%) and J00–J06 acute upper respiratory infections (−69.3%)."),
        ("3  Elective-throughput categories also fell sharply",
         "H25–H28 cataracts (−46.2%) and M00–M25 arthropathies (−52.8%) are both large rectangles, so their absolute losses are substantial too."),
        ("4  Essential demand was more resilient",
         "Pregnancy/birth, circulatory disease and mental-health groups are much paler, indicating smaller falls than respiratory or musculoskeletal care."),
        ("5  The pattern suggests two different mechanisms",
         "Reduced social contact lowered many community-facing infections, while disrupted routine/elective pathways cut high-volume planned care."),
    ]

    y = 0.69
    for title, body in sections:
        axr.text(0.06, y, title, fontsize=11.6, fontweight="bold", color="#23313F", va="top")
        axr.text(0.06, y - 0.045, body, fontsize=10.2, color="#44525E", va="top", wrap=True)
        y -= 0.16

    axr.text(0.06, 0.05, "Amber outlines mark example blocks discussed in the interpretation.",
             fontsize=9.4, color="#7A848C")

    fig.savefig(OUTPUT_IMAGE, dpi=220, bbox_inches="tight")
    print(f"Saved {OUTPUT_IMAGE}")

if __name__ == "__main__":
    main()
