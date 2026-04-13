#!/usr/bin/env python3
"""
Generate Part B reporting figures, written insights, and a lineage diagram.
"""
from pathlib import Path
import json

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


BASE = Path("/Users/lizhengtao/Desktop/MLops/assignment1/partb")
DB_PATH = BASE / "partb.duckdb"
FIG_DIR = BASE / "reports" / "figures"
REPORTS_DIR = BASE / "reports"


def save_age_band_chart(con):
    df = con.execute("""
        select age_band, gender, avg_total_lift
        from rpt_age_band_summary
        order by case age_band
            when '18-24' then 1
            when '25-29' then 2
            when '30-34' then 3
            when '35-39' then 4
            else 5
        end, gender
    """).fetchdf()

    pivot = df.pivot(index="age_band", columns="gender", values="avg_total_lift")
    ax = pivot.plot(kind="bar", figsize=(9, 5), color=["#1f77b4", "#ff7f0e"])
    ax.set_title("Average Total Lift by Age Band and Gender")
    ax.set_xlabel("Age Band")
    ax.set_ylabel("Average Total Lift (lbs)")
    ax.legend(title="Gender")
    plt.tight_layout()
    out = FIG_DIR / "avg_total_lift_by_age_band.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    return out


def save_region_chart(con):
    df = con.execute("""
        select region, athlete_count, avg_total_lift
        from rpt_region_summary
        order by avg_total_lift desc
        limit 10
    """).fetchdf()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(df["region"], df["avg_total_lift"], color="#136f63")
    ax.invert_yaxis()
    ax.set_title("Top 10 Regions by Average Total Lift")
    ax.set_xlabel("Average Total Lift (lbs)")
    plt.tight_layout()
    out = FIG_DIR / "top_regions_by_avg_total_lift.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    return out


def save_background_chart(con):
    df = con.execute("""
        select training_background, mention_count, avg_total_lift
        from rpt_background_summary
        order by avg_total_lift desc
        limit 8
    """).fetchdf()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(df["training_background"], df["avg_total_lift"], color="#17324d")
    ax.set_title("Average Total Lift by Training Background")
    ax.set_ylabel("Average Total Lift (lbs)")
    ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    out = FIG_DIR / "background_avg_total_lift.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    return out


def save_lineage_diagram():
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis("off")

    nodes = {
        "seed": (0.10, 0.50, "Seed\nathletes_v2"),
        "stg": (0.40, 0.50, "Staging\nstg_athletes_v2"),
        "age": (0.75, 0.75, "Report Mart\nrpt_age_band_summary"),
        "region": (0.75, 0.50, "Report Mart\nrpt_region_summary"),
        "bg": (0.75, 0.25, "Report Mart\nrpt_background_summary"),
    }

    for key, (x, y, label) in nodes.items():
        width = 0.18 if key != "stg" else 0.22
        height = 0.16
        box = plt.Rectangle((x - width / 2, y - height / 2), width, height,
                            facecolor="#f8fbfd", edgecolor="#17324d", linewidth=2)
        ax.add_patch(box)
        ax.text(x, y, label, ha="center", va="center", fontsize=11)

    arrows = [("seed", "stg"), ("stg", "age"), ("stg", "region"), ("stg", "bg")]
    for start, end in arrows:
        x1, y1, _ = nodes[start]
        x2, y2, _ = nodes[end]
        ax.annotate(
            "", xy=(x2 - 0.11, y2), xytext=(x1 + 0.11, y1),
            arrowprops=dict(arrowstyle="->", lw=2, color="#136f63")
        )

    ax.set_title("dbt Lineage for Part B Reporting Analysis", fontsize=14, fontweight="bold")
    out = FIG_DIR / "partb_lineage_diagram.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    return out


def write_insights(con):
    region = con.execute("""
        select region, athlete_count, avg_total_lift
        from rpt_region_summary
        order by avg_total_lift desc
        limit 3
    """).fetchdf()

    age = con.execute("""
        select age_band, gender, avg_total_lift
        from rpt_age_band_summary
        order by avg_total_lift desc
        limit 4
    """).fetchdf()

    bg = con.execute("""
        select training_background, mention_count, avg_total_lift
        from rpt_background_summary
        order by avg_total_lift desc
        limit 3
    """).fetchdf()

    insights = [
        f"Top region by average total_lift: {region.iloc[0]['region']} ({region.iloc[0]['avg_total_lift']:.2f} lbs).",
        f"The strongest age/gender segment is {age.iloc[0]['gender']} athletes aged {age.iloc[0]['age_band']} with an average total_lift of {age.iloc[0]['avg_total_lift']:.2f} lbs.",
        f"Training background with the highest average total_lift is {bg.iloc[0]['training_background']} ({bg.iloc[0]['avg_total_lift']:.2f} lbs).",
        "The reporting pipeline separates source data, staging logic, and reporting marts, making the descriptive analysis reproducible and easy to audit.",
    ]

    md = REPORTS_DIR / "partb_insights.md"
    md.write_text(
        "# Part B Insights\n\n" +
        "\n".join([f"- {item}" for item in insights]) + "\n",
        encoding="utf-8",
    )

    js = REPORTS_DIR / "partb_insights.json"
    js.write_text(json.dumps({"insights": insights}, indent=2), encoding="utf-8")

    return insights


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_PATH))
    outputs = {
        "age_band_chart": str(save_age_band_chart(con)),
        "region_chart": str(save_region_chart(con)),
        "background_chart": str(save_background_chart(con)),
        "lineage_diagram": str(save_lineage_diagram()),
    }
    insights = write_insights(con)
    summary_path = REPORTS_DIR / "partb_assets.json"
    summary_path.write_text(json.dumps({"outputs": outputs, "insights": insights}, indent=2), encoding="utf-8")
    print(json.dumps({"outputs": outputs, "insights": insights}, indent=2))


if __name__ == "__main__":
    main()
