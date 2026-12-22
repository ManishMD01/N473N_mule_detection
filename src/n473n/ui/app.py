"""Streamlit analyst dashboard."""

from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from n473n.api.deps import PlatformService
from n473n.config import load_settings
from n473n.llm.investigator import InvestigationSkipped
from n473n.ui.viz import network_figure

st.set_page_config(page_title="N473N Mule Detection", page_icon="🛡️", layout="wide")


@st.cache_resource(show_spinner="Loading dataset, model, and features...")
def cached_service() -> PlatformService:
    return PlatformService.build(load_settings())


def _gauge(score: float, threshold: float) -> go.Figure:
    color = "#d62728" if score >= threshold else "#2ca02c"
    return go.Figure(
        go.Indicator(
            mode="gauge+indicator",
            value=score,
            gauge={
                "axis": {"range": [0, 1]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, max(threshold - 0.1, 0)], "color": "#e8f5e9"},
                    {"range": [max(threshold - 0.1, 0), threshold], "color": "#fff8e1"},
                    {"range": [threshold, 1], "color": "#ffebee"},
                ],
            },
            title={"text": f"Calibrated mule risk: {score:.3f}"},
        )
    )


def _driver_chart(drivers: list[dict]) -> go.Figure:
    if not drivers:
        return go.Figure()
    ordered = sorted(drivers, key=lambda item: item["abs_shap"], reverse=True)
    labels = [item["feature"] for item in ordered][::-1]
    values = [item["shap_value"] for item in ordered][::-1]
    colors = ["#d62728" if value >= 0 else "#1f77b4" for value in values]
    figure = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker={"color": colors}))
    figure.update_layout(
        title="Top SHAP risk drivers",
        xaxis_title="SHAP contribution to risk",
        height=420,
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
    )
    return figure


def main() -> None:
    st.sidebar.title("N473N Controls")
    threshold = st.sidebar.slider(
        "Investigation threshold",
        min_value=0.50,
        max_value=0.95,
        value=float(load_settings().ml.threshold),
        step=0.01,
    )
    force = st.sidebar.checkbox("Force investigation below threshold", value=False)
    if st.sidebar.button("Reload data and model", use_container_width=True):
        st.cache_resource.clear()
        st.rerun()
    st.sidebar.caption(
        "Synthetic data for demonstration only. Do not use for real compliance decisions."
    )

    try:
        service = cached_service()
    except Exception as exc:
        st.error(f"Unable to load the platform: {exc}")
        st.info("Run `python scripts/train_model.py` or `python scripts/run_demo.py` first.")
        return

    labels = service.dataset.labels
    mule_rate = sum(1 for label in labels if label.is_mule) / max(len(labels), 1)
    avg_risk = float(service.scores_df["mule_risk_score"].mean())
    flagged = service.flagged_accounts(threshold=threshold, limit=200)

    st.title("AI Money Mule Detection")
    st.caption(
        "Graph analytics + gradient-boosted risk scoring + LLM-assisted investigation "
        "(deterministic mock fallback when no LLM key is configured)."
    )

    metric_columns = st.columns(4)
    metric_columns[0].metric("Accounts", f"{len(service.dataset.accounts):,}")
    metric_columns[1].metric("Flagged accounts", f"{len(flagged):,}")
    metric_columns[2].metric("Mean risk score", f"{avg_risk:.3f}")
    metric_columns[3].metric("Synthetic mule prevalence", f"{mule_rate:.1%}")

    candidate_ids = [item["account_id"] for item in flagged]
    if not candidate_ids:
        candidate_ids = service.scores_df.nlargest(20, "mule_risk_score")["account_id"].tolist()
    selected_id = st.sidebar.selectbox("Inspect account", candidate_ids, index=0)

    flagged_table = pd.DataFrame(
        [
            {
                "rank": item["rank"],
                "account_id": item["account_id"],
                "risk": round(item["mule_risk_score"], 4),
                **item["account"],
            }
            for item in flagged
        ]
    )

    tab_flagged, tab_detail, tab_model = st.tabs(
        ["Flagged accounts", "Account investigation", "Model & graph"]
    )

    with tab_flagged:
        st.subheader("Accounts at or above threshold")
        if flagged_table.empty:
            st.info("No accounts currently meet the selected threshold.")
        else:
            st.dataframe(flagged_table, hide_index=True, use_container_width=True)
            st.caption(
                f"Showing up to 200 accounts. The selected account in the sidebar "
                f"is **{selected_id}**."
            )

    with tab_detail:
        try:
            score_payload = service.score_account(selected_id)
        except KeyError:
            st.error("Selected account was not found.")
            return

        left, right = st.columns([1, 2])
        with left:
            st.plotly_chart(
                _gauge(score_payload["mule_risk_score"], threshold), use_container_width=True
            )
            st.metric("Raw model score", f"{score_payload['raw_risk_score']:.4f}")
            st.metric("Threshold", f"{score_payload['threshold']:.2f}")
            st.metric("Flagged", "Yes" if score_payload["flagged"] else "No")
        with right:
            st.subheader("Account summary")
            account = score_payload["account"]
            st.dataframe(
                pd.DataFrame([account]).T.rename(columns={0: "value"}),
                hide_index=True,
                use_container_width=True,
            )

        subtab_overview, subtab_network, subtab_drivers, subtab_investigation = st.tabs(
            ["Overview", "Network", "Risk drivers", "LLM investigation"]
        )

        with subtab_overview:
            st.subheader("Top behavioral and graph features")
            feature_items = sorted(
                score_payload["features"].items(),
                key=lambda item: abs(item[1]),
                reverse=True,
            )[:20]
            st.dataframe(
                pd.DataFrame(
                    [{"feature": key, "value": float(value)} for key, value in feature_items]
                ),
                hide_index=True,
                use_container_width=True,
            )
            st.caption(
                "Values are raw engineered features; use the risk-drivers tab for SHAP "
                "contributions."
            )

        with subtab_network:
            depth = st.slider("Graph depth", min_value=1, max_value=3, value=2)
            try:
                network_payload = service.network(
                    selected_id, depth=depth, max_nodes=150
                )
                figure = network_figure(
                    network_payload["nodes"],
                    network_payload["edges"],
                    center_id=selected_id,
                )
                st.plotly_chart(figure, use_container_width=True)
                if network_payload["truncated"]:
                    st.warning(
                        f"Subgraph truncated to {network_payload['included_nodes']} "
                        f"nodes; increase the cap via the API for the full neighborhood."
                    )
                st.write(
                    f"Subgraph: {len(network_payload['nodes'])} nodes, "
                    f"{len(network_payload['edges'])} edges, community size "
                    f"{network_payload['community_size']}."
                )
            except KeyError as exc:
                st.error(str(exc))

        with subtab_drivers:
            drivers = score_payload["top_drivers"]
            st.plotly_chart(_driver_chart(drivers), use_container_width=True)
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "feature": item["feature"],
                            "value": round(item["value"], 6),
                            "shap_value": round(item["shap_value"], 6),
                            "abs_shap": round(item["abs_shap"], 6),
                            "direction": item["direction"],
                        }
                        for item in drivers
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )

        with subtab_investigation:
            st.subheader("Investigation co-pilot")
            st.caption(
                f"Triggers above {service.settings.llm.trigger_threshold:.2f}; "
                "use the sidebar force option to review lower-risk accounts manually."
            )
            if st.button("Run investigation", type="primary"):
                try:
                    investigation_result = service.investigate(selected_id, force=force)
                    st.session_state["investigation_result"] = investigation_result
                    st.session_state["investigation_account"] = selected_id
                except InvestigationSkipped as exc:
                    st.warning(str(exc))
                except KeyError as exc:
                    st.error(str(exc))

            stored_result = st.session_state.get("investigation_result")
            result = stored_result
            if result and st.session_state.get("investigation_account") == selected_id:
                report = result["report"]
                st.success(f"Source: {report.analysis_source.upper()}")
                if report.fallback_reason:
                    st.info(f"LLM fallback: {report.fallback_reason}")
                left, middle, right = st.columns(3)
                left.metric("Confidence", f"{report.confidence:.2%}")
                middle.metric("Typology", report.typology)
                right.metric("Complicity", report.complicity_assessment)

                st.markdown("### Risk narrative")
                st.write(report.risk_narrative)
                st.markdown("### Draft SAR summary")
                st.info(report.sar_summary)

                st.markdown("### Recommended actions")
                st.dataframe(
                    pd.DataFrame({"action": report.recommended_actions}),
                    hide_index=True,
                    use_container_width=True,
                )
                with st.expander("Key evidence and JSON"):
                    st.write("\n".join(f"- {item}" for item in report.key_evidence))
                    st.download_button(
                        "Download investigation JSON",
                        data=json.dumps(result["report"], indent=2),
                        file_name=f"investigation_{selected_id}.json",
                        mime="application/json",
                    )

    with tab_model:
        st.subheader("Model performance")
        metrics = service.bundle.metadata.get("metrics_at_threshold", {})
        st.dataframe(
            pd.DataFrame(
                [
                    {"metric": key, "value": value}
                    for key, value in metrics.items()
                    if key != "confusion_matrix"
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.write("Confusion matrix at threshold:")
        st.dataframe(
            pd.DataFrame(
                metrics.get("confusion_matrix", [[]]),
                index=["actual 0", "actual 1"],
                columns=["predicted 0", "predicted 1"],
            )
        )
        st.subheader("SHAP feature ranking")
        shap_features = service.bundle.metadata.get("shap", {}).get("features", [])
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "feature": item["feature"],
                        "mean_abs_shap": round(item["mean_abs_shap"], 6),
                    }
                    for item in shap_features[:25]
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.caption("Features: " + str(len(service.bundle.feature_columns)))


if __name__ == "__main__":
    main()
