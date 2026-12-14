"""Keep headline estimate values visible while users inspect the details."""
from csv import DictWriter
from io import StringIO

import streamlit as st

from .cost_rows import cost_rows
from .measurement_evidence import render_evidence


def render_results(result, included, photo, options):
    st.header("Estimate", anchor=False)
    with st.container(key="estimate_metrics"):
        area, paint, total = st.columns(3, gap="small")
        area.metric("Paintable wall", f'{result["paintable_area_m2"]:,.2f} m²')
        paint.metric("Paint required", f'{result["paint_quantity_l"]:,.2f} L')
        total.metric("Estimated cost", f'₹{result["total_cost"]:,.2f}')
    st.caption("Costs use your rates. Area depends on the photo and calibration.")

    costs, evidence = st.tabs(
        ["Cost breakdown", "Measurement evidence"], on_change="rerun", key="estimate_detail",
    )
    if costs.open:
        with costs:
            _render_costs(result, included, options)
    if evidence.open:
        with evidence:
            render_evidence(result, photo, options)


def _render_costs(result, included, options):
    rows = cost_rows(result, included, options)
    st.dataframe(rows, hide_index=True, width="stretch", column_config={
        "Cost (₹)": st.column_config.NumberColumn(format="%.2f"),
    })
    csv = StringIO()
    writer = DictWriter(csv, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    writer.writerow({"Item": "Total", "Cost (₹)": round(result["total_cost"], 2)})
    st.download_button(
        "Download estimate", csv.getvalue().encode("utf-8-sig"), "wall-paint-estimate.csv",
        "text/csv", icon=":material/download:", on_click="ignore",
    )
