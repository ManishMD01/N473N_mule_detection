"""Plotly helpers for interactive subgraph visualization."""

from __future__ import annotations

import networkx as nx
import plotly.graph_objects as go


def network_figure(
    nodes: list[dict],
    edges: list[dict],
    center_id: str | None = None,
) -> go.Figure:
    graph = nx.Graph()
    for node in nodes:
        graph.add_node(node["id"], type=node.get("type", "account"))
    for edge in edges:
        graph.add_edge(edge["source"], edge["target"], type=edge.get("type", "edge"))

    if graph.number_of_nodes() == 0:
        return go.Figure()

    if center_id in graph:
        graph.nodes[center_id]["center"] = True
    positions = nx.spring_layout(graph, seed=42, k=1.1, iterations=80)

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for source, target in graph.edges:
        x0, y0 = positions[source]
        x1, y1 = positions[target]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    colors: list[str] = []
    sizes: list[int] = []
    hover: list[str] = []
    for node in graph.nodes:
        kind = nx.get_node_attributes(graph, "type").get(node, "account")
        if node == center_id:
            colors.append("#d62728")
            sizes.append(28)
        elif kind == "account":
            colors.append("#1f77b4")
            sizes.append(14)
        elif kind == "device":
            colors.append("#ff7f0e")
            sizes.append(9)
        else:
            colors.append("#2ca02c")
            sizes.append(9)
        hover.append(f"{kind}: {node}")

    figure = go.Figure(
        data=[
            go.Scatter(
                x=edge_x,
                y=edge_y,
                mode="lines",
                line={"width": 0.8, "color": "#aaaaaa"},
                hoverinfo="none",
                showlegend=False,
            ),
            go.Scatter(
                x=[positions[node][0] for node in graph.nodes],
                y=[positions[node][1] for node in graph.nodes],
                mode="markers",
                marker={
                    "size": sizes,
                    "color": colors,
                    "line": {"width": 0.5, "color": "white"},
                },
                text=hover,
                hoverinfo="text",
                name="entities",
            ),
        ],
        layout=go.Layout(
            title="Transaction and entity subgraph",
            showlegend=False,
            xaxis={"visible": False},
            yaxis={"visible": False},
            height=520,
            margin={"l": 10, "r": 10, "t": 40, "b": 10},
        ),
    )
    return figure
