"""
Weekly defect report exporter for Power BI.
Queries PostgreSQL detection logs and exports to Excel.

Usage:
    python scripts/export_weekly_report.py --output reports/week_2025_17.xlsx
"""
import argparse
import os
from datetime import datetime, timedelta

import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

load_dotenv()


def export_report(output_path: str, days: int = 7):
    engine = create_engine(os.getenv("DATABASE_URL"))
    since = datetime.utcnow() - timedelta(days=days)

    query = text("""
        SELECT
            image_id,
            source,
            defect_count,
            created_at,
            jsonb_array_length(detections::jsonb) AS detection_count
        FROM detection_logs
        WHERE created_at >= :since
        ORDER BY created_at DESC
    """)

    with engine.connect() as conn:
        df = pd.read_sql(query, conn, params={"since": since})

    summary = df.groupby(pd.Grouper(key="created_at", freq="D")).agg(
        total_images=("image_id", "count"),
        total_defects=("defect_count", "sum"),
        avg_defects_per_image=("defect_count", "mean"),
    ).reset_index()

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Raw Detections", index=False)
        summary.to_excel(writer, sheet_name="Daily Summary", index=False)

    print(f"Report exported to {output_path}")
    print(f"Total detections: {df['defect_count'].sum()}")
    print(f"Total images processed: {len(df)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=f"reports/defect_report_{datetime.now().strftime('%Y_%W')}.xlsx")
    parser.add_argument("--days", type=int, default=7)
    args = parser.parse_args()
    export_report(args.output, args.days)
