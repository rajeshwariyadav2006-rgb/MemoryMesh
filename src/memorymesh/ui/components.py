"""Reusable UI components, styling, badges, and interactive NetworkX graph renderer."""

from __future__ import annotations

import json
from typing import Any

import networkx as nx
import streamlit as st
import streamlit.components.v1 as components

DECISION_COLORS: dict[str, str] = {
    "ADD": "#10b981",
    "UPDATE": "#3b82f6",
    "COEXIST": "#8b5cf6",
    "DUPLICATE": "#64748b",
    "CONFLICT": "#ef4444",
    "REJECT": "#f97316",
    "NEEDS_REVIEW": "#eab308",
}

NODE_COLORS: dict[str, str] = {
    "Memory": "#3b82f6",
    "Entity": "#10b981",
    "Source": "#f59e0b",
    "Event": "#ec4899",
    "Project": "#8b5cf6",
    "Context": "#06b6d4",
}

EDGE_COLORS: dict[str, str] = {
    "HAS_ATTRIBUTE": "#64748b",
    "SUPERSEDED_BY": "#f97316",
    "CONTRADICTS": "#ef4444",
    "SUPPORTED_BY": "#10b981",
    "DERIVED_FROM": "#ec4899",
    "DEPENDS_ON": "#eab308",
    "COEXISTS_WITH": "#8b5cf6",
    "BELONGS_TO": "#06b6d4",
}


def inject_custom_css() -> None:
    """Inject clean, modern dark/slate styling for the MemoryMesh dashboard."""
    st.markdown(
        """
        <style>
        :root { color-scheme: dark; }
        [data-testid="stAppViewContainer"] {
            background:
              radial-gradient(ellipse at 12% 0%, rgba(37,99,235,.14), transparent 36%),
              linear-gradient(145deg, #080f1e 0%, #0b1426 52%, #0d1b31 100%);
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #081426 0%, #0c1b31 100%);
            border-right: 1px solid rgba(96,165,250,.18);
        }
        [data-testid="stSidebar"] h1 { color: #dbeafe; letter-spacing: .04em; }
        h1, h2, h3 { color: #e5efff; letter-spacing: -.025em; }
        [data-testid="stMetric"] {
            background: linear-gradient(145deg, rgba(20,39,67,.88), rgba(12,27,48,.92));
            border: 1px solid rgba(96,165,250,.22);
            border-radius: 14px;
            padding: 14px 16px;
            box-shadow: 0 8px 24px rgba(0,0,0,.14);
        }
        [data-testid="stMetricValue"] { color: #67e8f9; }
        .stButton > button[kind="primary"], button[kind="primary"] {
            background: linear-gradient(100deg, #2563eb, #0891b2);
            border: 0;
            border-radius: 10px;
            font-weight: 700;
        }
        .stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div {
            border-radius: 10px;
        }
        [data-testid="stDataFrame"] {
            border: 1px solid rgba(96,165,250,.16);
            border-radius: 12px;
            overflow: hidden;
        }
        .mm-badge {
            display: inline-block;
            padding: 2px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            color: #ffffff;
            letter-spacing: 0.03em;
        }
        .mm-card {
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 10px;
            padding: 14px 16px;
            margin-bottom: 10px;
            background: rgba(15, 23, 42, 0.04);
        }
        .mm-muted {
            color: #64748b;
            font-size: 0.85rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def decision_badge(decision_value: str) -> str:
    color = DECISION_COLORS.get(decision_value, "#475569")
    return f'<span class="mm-badge" style="background:{color};">{decision_value}</span>'


def render_interactive_graph(
    graph_data: dict[str, list[dict[str, Any]]],
    height: int = 580,
) -> None:
    """Render a self-contained offline interactive HTML5/Canvas NetworkX graph."""
    nodes = graph_data.get("nodes", [])
    edges = graph_data.get("edges", [])

    if not nodes:
        st.info("No graph nodes match the selected filters yet. Ingest memories or run the Demo.")
        return

    # Compute initial deterministic coordinates via NetworkX spring_layout
    g = nx.Graph()
    for n in nodes:
        g.add_node(n["id"])
    for e in edges:
        g.add_edge(e["source"], e["target"])

    pos = nx.spring_layout(g, k=1.4 / max(1.0, len(nodes) ** 0.35), seed=42, iterations=70)

    payload_nodes = []
    for n in nodes:
        x, y = pos.get(n["id"], (0.0, 0.0))
        ntype = n.get("node_type", "Memory")
        payload_nodes.append(
            {
                "id": n["id"],
                "label": str(n.get("label", n["id"]))[:38],
                "full_label": str(n.get("label", n["id"])),
                "node_type": ntype,
                "color": NODE_COLORS.get(ntype, "#64748b"),
                "status": n.get("status", ""),
                "confidence": n.get("confidence", ""),
                "content": n.get("content", ""),
                "context": n.get("context", ""),
                "source_type": n.get("source_type", ""),
                "reliability": n.get("reliability", ""),
                "x": float(x) * 320 + 460,
                "y": float(y) * 210 + 260,
            }
        )

    payload_edges = [
        {
            "source": e["source"],
            "target": e["target"],
            "edge_type": e.get("edge_type", ""),
            "reason": e.get("reason", ""),
            "color": EDGE_COLORS.get(e.get("edge_type", ""), "#94a3b8"),
        }
        for e in edges
    ]

    html_doc = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8" />
    <style>
      body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #e2e8f0; }}
      #wrap {{ display: flex; height: {height}px; width: 100%; border: 1px solid #334155; border-radius: 10px; overflow: hidden; }}
      #canvas-box {{ position: relative; flex: 1; background: radial-gradient(circle at center, #1e293b 0%, #0f172a 100%); }}
      canvas {{ display: block; width: 100%; height: 100%; cursor: grab; }}
      canvas:active {{ cursor: grabbing; }}
      #inspector {{ width: 290px; background: #111827; border-left: 1px solid #334155; padding: 14px; overflow-y: auto; font-size: 13px; }}
      .tag {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; color: #fff; margin-bottom: 6px; }}
      .legend {{ position: absolute; top: 10px; left: 10px; background: rgba(15,23,42,0.85); padding: 8px 10px; border-radius: 8px; border: 1px solid #334155; font-size: 11px; }}
      .legend-item {{ display: inline-flex; align-items: center; margin-right: 10px; }}
      .dot {{ width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; display: inline-block; }}
      .controls {{ position: absolute; bottom: 10px; left: 10px; display: flex; gap: 6px; }}
      button {{ background: #1e293b; color: #e2e8f0; border: 1px solid #475569; border-radius: 6px; padding: 4px 9px; cursor: pointer; font-size: 12px; }}
      button:hover {{ background: #334155; }}
      .kv {{ margin: 6px 0; line-height: 1.4; }}
      .k {{ color: #94a3b8; font-weight: 600; }}
      .edge-item {{ padding: 6px; background: #1e293b; border-radius: 6px; margin-top: 6px; font-size: 12px; }}
    </style>
    </head>
    <body>
      <div id="wrap">
        <div id="canvas-box">
          <canvas id="gcanvas"></canvas>
          <div class="legend">
            <span class="legend-item"><span class="dot" style="background:#3b82f6"></span>Memory</span>
            <span class="legend-item"><span class="dot" style="background:#10b981"></span>Entity</span>
            <span class="legend-item"><span class="dot" style="background:#f59e0b"></span>Source</span>
            <span class="legend-item"><span class="dot" style="background:#8b5cf6"></span>Project</span>
            <span class="legend-item"><span class="dot" style="background:#06b6d4"></span>Context</span>
            <span class="legend-item"><span class="dot" style="background:#ec4899"></span>Event</span>
          </div>
          <div class="controls">
            <button onclick="zoomBy(1.2)">+ Zoom</button>
            <button onclick="zoomBy(0.83)">- Zoom</button>
            <button onclick="resetView()">Reset View</button>
          </div>
        </div>
        <div id="inspector">
          <div style="font-weight:700; font-size:14px; margin-bottom:8px;">Node & Edge Inspector</div>
          <div id="inspector-body" style="color:#94a3b8;">Click any node to inspect relationships, provenance, and status. Drag nodes to rearrange; scroll to zoom.</div>
        </div>
      </div>

      <script>
        const nodes = {json.dumps(payload_nodes)};
        const edges = {json.dumps(payload_edges)};
        const nodeMap = new Map(nodes.map(n => [n.id, n]));

        const canvas = document.getElementById("gcanvas");
        const ctx = canvas.getContext("2d");
        let scale = 1.0, offsetX = 0, offsetY = 0;
        let selectedId = null;
        let draggingNode = null;
        let panning = false, lastX = 0, lastY = 0;

        function resize() {{
          const box = document.getElementById("canvas-box");
          canvas.width = box.clientWidth * window.devicePixelRatio;
          canvas.height = box.clientHeight * window.devicePixelRatio;
          ctx.setTransform(window.devicePixelRatio, 0, 0, window.devicePixelRatio, 0, 0);
          draw();
        }}
        window.addEventListener("resize", resize);

        function screenToWorld(sx, sy) {{
          return {{ x: (sx - offsetX) / scale, y: (sy - offsetY) / scale }};
        }}

        function zoomBy(factor) {{
          scale = Math.max(0.25, Math.min(3.0, scale * factor));
          draw();
        }}

        function resetView() {{
          scale = 1.0; offsetX = 0; offsetY = 0;
          draw();
        }}

        function drawArrow(x1, y1, x2, y2, color, label) {{
          const dx = x2 - x1, dy = y2 - y1;
          const dist = Math.hypot(dx, dy);
          if (dist < 1) return;
          const ux = dx / dist, uy = dy / dist;
          const r = 15;
          const sx = x1 + ux * r, sy = y1 + uy * r;
          const ex = x2 - ux * r, ey = y2 - uy * r;

          ctx.strokeStyle = color;
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.moveTo(sx, sy);
          ctx.lineTo(ex, ey);
          ctx.stroke();

          // Arrowhead
          const head = 7;
          const angle = Math.atan2(ey - sy, ex - sx);
          ctx.fillStyle = color;
          ctx.beginPath();
          ctx.moveTo(ex, ey);
          ctx.lineTo(ex - head * Math.cos(angle - Math.PI/6), ey - head * Math.sin(angle - Math.PI/6));
          ctx.lineTo(ex - head * Math.cos(angle + Math.PI/6), ey - head * Math.sin(angle + Math.PI/6));
          ctx.closePath();
          ctx.fill();

          if (scale >= 0.75) {{
            const mx = (sx + ex) / 2, my = (sy + ey) / 2;
            ctx.font = "9px sans-serif";
            ctx.fillStyle = "#cbd5e1";
            ctx.textAlign = "center";
            ctx.fillText(label, mx, my - 3);
          }}
        }}

        function draw() {{
          const w = canvas.width / window.devicePixelRatio;
          const h = canvas.height / window.devicePixelRatio;
          ctx.clearRect(0, 0, w, h);
          ctx.save();
          ctx.translate(offsetX, offsetY);
          ctx.scale(scale, scale);

          for (const e of edges) {{
            const s = nodeMap.get(e.source);
            const t = nodeMap.get(e.target);
            if (!s || !t) continue;
            const highlight = selectedId && (e.source === selectedId || e.target === selectedId);
            ctx.globalAlpha = selectedId ? (highlight ? 1.0 : 0.22) : 0.78;
            drawArrow(s.x, s.y, t.x, t.y, e.color, e.edge_type);
          }}

          for (const n of nodes) {{
            const isSel = n.id === selectedId;
            ctx.globalAlpha = 1.0;
            ctx.beginPath();
            const rad = n.node_type === "Memory" ? 13 : 10;
            ctx.arc(n.x, n.y, isSel ? rad + 3 : rad, 0, Math.PI * 2);
            ctx.fillStyle = n.color;
            ctx.fill();
            ctx.lineWidth = isSel ? 3 : 1.5;
            ctx.strokeStyle = isSel ? "#ffffff" : "#0f172a";
            ctx.stroke();

            ctx.font = "11px sans-serif";
            ctx.fillStyle = "#f8fafc";
            ctx.textAlign = "center";
            ctx.fillText(n.label, n.x, n.y + rad + 13);
          }}
          ctx.restore();
        }}

        function showInspector(n) {{
          const body = document.getElementById("inspector-body");
          const outEdges = edges.filter(e => e.source === n.id);
          const inEdges = edges.filter(e => e.target === n.id);
          let html = `<span class="tag" style="background:${{n.color}}">${{n.node_type}}</span>`;
          html += `<div class="kv"><span class="k">ID:</span> ${{n.id}}</div>`;
          html += `<div class="kv"><span class="k">Label:</span> ${{n.full_label}}</div>`;
          if (n.status) html += `<div class="kv"><span class="k">Status:</span> ${{n.status}}</div>`;
          if (n.confidence !== "") html += `<div class="kv"><span class="k">Confidence:</span> ${{n.confidence}}</div>`;
          if (n.context) html += `<div class="kv"><span class="k">Context:</span> ${{n.context}}</div>`;
          if (n.content) html += `<div class="kv"><span class="k">Content:</span> ${{n.content}}</div>`;
          if (n.source_type) html += `<div class="kv"><span class="k">Source Type:</span> ${{n.source_type}}</div>`;
          if (n.reliability !== "") html += `<div class="kv"><span class="k">Reliability:</span> ${{n.reliability}}</div>`;

          if (outEdges.length) {{
            html += `<div class="kv" style="margin-top:10px;"><span class="k">Outgoing (${{outEdges.length}}):</span></div>`;
            for (const e of outEdges) {{
              html += `<div class="edge-item"><b style="color:${{e.color}}">${{e.edge_type}}</b> → ${{e.target}}<br/><span style="color:#94a3b8">${{e.reason}}</span></div>`;
            }}
          }}
          if (inEdges.length) {{
            html += `<div class="kv" style="margin-top:10px;"><span class="k">Incoming (${{inEdges.length}}):</span></div>`;
            for (const e of inEdges) {{
              html += `<div class="edge-item">${{e.source}} → <b style="color:${{e.color}}">${{e.edge_type}}</b><br/><span style="color:#94a3b8">${{e.reason}}</span></div>`;
            }}
          }}
          body.innerHTML = html;
        }}

        canvas.addEventListener("mousedown", (ev) => {{
          const rect = canvas.getBoundingClientRect();
          const sx = ev.clientX - rect.left, sy = ev.clientY - rect.top;
          const pt = screenToWorld(sx, sy);
          lastX = sx; lastY = sy;

          for (let i = nodes.length - 1; i >= 0; i--) {{
            const n = nodes[i];
            if (Math.hypot(pt.x - n.x, pt.y - n.y) <= 16) {{
              draggingNode = n;
              selectedId = n.id;
              showInspector(n);
              draw();
              return;
            }}
          }}
          panning = true;
        }});

        window.addEventListener("mousemove", (ev) => {{
          const rect = canvas.getBoundingClientRect();
          const sx = ev.clientX - rect.left, sy = ev.clientY - rect.top;
          if (draggingNode) {{
            const pt = screenToWorld(sx, sy);
            draggingNode.x = pt.x;
            draggingNode.y = pt.y;
            draw();
          }} else if (panning) {{
            offsetX += (sx - lastX);
            offsetY += (sy - lastY);
            lastX = sx; lastY = sy;
            draw();
          }}
        }});

        window.addEventListener("mouseup", () => {{
          draggingNode = null;
          panning = false;
        }});

        canvas.addEventListener("wheel", (ev) => {{
          ev.preventDefault();
          const factor = ev.deltaY < 0 ? 1.1 : 0.91;
          zoomBy(factor);
        }});

        resize();
      </script>
    </body>
    </html>
    """
    components.html(html_doc, height=height + 10, scrolling=False)
