from pathlib import Path
import html
import json

import pandas as pd
import plotly.express as px
import streamlit as st

# =========================================================
# CROWDVISION ANALYTICS
# =========================================================

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"

VIDEO_CANDIDATES = [
    ROOT / "assets" / "crowdvision_demo.mp4",
    OUTPUT / "test_video.mp4",
    OUTPUT / "test_video_cropped.mp4",
    OUTPUT / "test_video_dashboard.mp4",
    OUTPUT / "test_video_clean.mp4",
    OUTPUT / "test_video_tracked.mp4",
]

CSV_PATH = OUTPUT / "events_clean.csv"
JSON_PATH = OUTPUT / "events_clean.json"

st.set_page_config(
    page_title="CrowdVision | Intelligence",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# CUSTOM DESIGN
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

/* Keep Streamlit header and sidebar controls visible */
[data-testid="stHeader"] {
    background: transparent !important;
    height: auto !important;
    visibility: visible !important;
}

[data-testid="stToolbar"] {
    display: flex !important;
    visibility: visible !important;
}

[data-testid="stDecoration"] {
    display: none !important;
}

#MainMenu {
    visibility: hidden;
}
footer {
    visibility: hidden;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 5% 0%, rgba(20,184,166,.12), transparent 28%),
        radial-gradient(circle at 95% 5%, rgba(59,130,246,.09), transparent 25%),
        #080e18;
    color: #e8eef7;
}

[data-testid="stSidebar"] {
    background: #0c1421;
    border-right: 1px solid rgba(148,163,184,.14);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1600px;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    letter-spacing: -.035em;
}

h1 {
    font-size: 2.3rem !important;
}

.eyebrow {
    color: #45d6ad;
    text-transform: uppercase;
    letter-spacing: .16em;
    font-size: .72rem;
    font-weight: 700;
}

.subtle {
    color: #91a0b5;
    font-size: .92rem;
}

.section-kicker {
    color: #45d6ad;
    font-size: .7rem;
    font-weight: 700;
    letter-spacing: .14em;
    text-transform: uppercase;
}

.metric-card {
    background: linear-gradient(145deg, #142234, #0d1725);
    border: 1px solid rgba(148,163,184,.16);
    border-radius: 16px;
    padding: 19px;
    min-height: 115px;
    box-shadow: 0 12px 28px rgba(0,0,0,.12);
}

.metric-label {
    color: #91a0b5;
    font-size: .76rem;
    font-weight: 600;
}

.metric-value {
    color: #f4f8fc;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.9rem;
    font-weight: 700;
    margin-top: 8px;
}

.metric-foot {
    color: #45d6ad;
    font-size: .72rem;
    margin-top: 6px;
}

.status-pill {
    display: inline-block;
    border: 1px solid rgba(69,214,173,.35);
    background: rgba(69,214,173,.10);
    color: #70e5c2;
    padding: 6px 11px;
    border-radius: 99px;
    font-size: .72rem;
    font-weight: 700;
}

/* Video presentation */
[data-testid="stVideo"] {
    border: 1px solid rgba(69,214,173,.22);
    border-radius: 15px;
    overflow: hidden;
    background: #080e18;
}

/* Custom event table */
.cv-table-wrap {
    border: 1px solid rgba(69,214,173,.18);
    border-radius: 13px;
    overflow-x: auto;
    background: #101b2a;
}

.cv-table {
    width: 100%;
    border-collapse: collapse;
    color: #dce7f2;
    font-size: 13px;
}

.cv-table th {
    background: #17283a;
    color: #70e5c2;
    text-align: left;
    padding: 13px 14px;
    font-weight: 700;
    white-space: nowrap;
    border-bottom: 1px solid rgba(69,214,173,.25);
}

.cv-table td {
    padding: 12px 14px;
    border-bottom: 1px solid rgba(148,163,184,.10);
    white-space: nowrap;
}

.cv-table tr:nth-child(even) {
    background: rgba(255,255,255,.025);
}

.cv-table tr:hover {
    background: rgba(69,214,173,.07);
}

.event-tag {
    color: #70e5c2;
    background: rgba(69,214,173,.10);
    border: 1px solid rgba(69,214,173,.22);
    border-radius: 6px;
    padding: 3px 7px;
    font-size: 11px;
    font-weight: 600;
}

div[data-testid="stDataFrame"] {
    border: 1px solid rgba(69,214,173,.18);
    border-radius: 12px;
}

.stButton button, .stDownloadButton button {
    border-radius: 9px;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# HELPERS
# =========================================================

def find_file(paths):
    return next((p for p in paths if p.is_file()), None)


def find_column(df, names):
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for name in names:
        if name.lower() in lookup:
            return lookup[name.lower()]
    return None


def get_duration(path):
    if path is None:
        return None

    try:
        import imageio_ffmpeg
        _, duration = imageio_ffmpeg.count_frames_and_secs(str(path))
        return duration if duration > 0 else None
    except Exception as exc:
        print(f"Video duration detection failed: {exc}")
        return None


def show_metric(label, value, note):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-foot">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def chart_style(fig, height=300):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#cbd5e1", "family": "DM Sans"},
        margin={"l": 12, "r": 12, "t": 35, "b": 15},
        xaxis={"gridcolor": "rgba(148,163,184,.10)"},
        yaxis={"gridcolor": "rgba(148,163,184,.10)"},
    )
    return fig


def display_zone(value):
    """Change presentation labels only; never modify source event data."""
    if pd.isna(value):
        return "Outside tracked areas"

    name = str(value).strip()

    replacements = {
        "Zone A - Stall Area": "Street Area A",
        "Zone B - Stall Area": "Street Area B",
        "Zone A": "Street Area A",
        "Zone B": "Street Area B",
    }

    return replacements.get(name, name)


def render_html_table(df):
    """Render a consistently styled HTML table."""
    if df.empty:
        st.info("No events available.")
        return

    safe_df = df.copy()

    if "zone" in safe_df.columns:
        safe_df["zone"] = safe_df["zone"].apply(display_zone)

    headers = "".join(
        f"<th>{html.escape(str(col).replace('_', ' ').title())}</th>"
        for col in safe_df.columns
    )

    rows = []

    for _, row in safe_df.iterrows():
        cells = []
        for col in safe_df.columns:
            value = row[col]
            value = "—" if pd.isna(value) else str(value)
            escaped = html.escape(value)

            if col == "event":
                escaped = f'<span class="event-tag">{escaped}</span>'

            cells.append(f"<td>{escaped}</td>")

        rows.append("<tr>" + "".join(cells) + "</tr>")

    st.markdown(
        '<div class="cv-table-wrap"><table class="cv-table">'
        f"<thead><tr>{headers}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table></div>",
        unsafe_allow_html=True,
    )


# =========================================================
# DATA
# =========================================================

video_path = find_file(VIDEO_CANDIDATES)

if CSV_PATH.exists():
    try:
        events = pd.read_csv(CSV_PATH)
    except Exception as exc:
        st.error(f"Could not read events_clean.csv: {exc}")
        events = pd.DataFrame()
else:
    events = pd.DataFrame()

event_col = find_column(events, ["event", "event_type", "type"])
track_col = find_column(events, ["track_id", "person_id", "stable_id", "id"])
action_col = find_column(events, ["action", "label", "behaviour", "behavior"])

event_counts = (
    events[event_col].astype(str).value_counts()
    if event_col and not events.empty
    else pd.Series(dtype="int64")
)

action_counts = (
    events[action_col].astype(str).value_counts()
    if action_col and not events.empty
    else pd.Series(dtype="int64")
)

unique_ids = (
    events[track_col].nunique()
    if track_col and not events.empty else 0
)

duration = get_duration(video_path)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("## 👁️ CrowdVision")
    st.caption("AI-powered crowd monitoring")
    st.markdown("---")

    page = st.radio(
        "Workspace",
        ["Overview", "Event Explorer", "About the System"],
    )

    st.markdown("---")
    st.markdown(
        '<span class="status-pill">● LOCAL ANALYSIS</span>',
        unsafe_allow_html=True,
    )
    st.caption("Street-scene person tracking and analytics.")
    st.markdown("---")
    st.caption("CrowdVision Analytics")


# =========================================================
# HEADER
# =========================================================

st.markdown(
    '<div class="eyebrow">COMPUTER VISION · MULTI-OBJECT TRACKING · STREET ANALYTICS</div>',
    unsafe_allow_html=True,
)

st.title("Crowd Intelligence Dashboard")

st.markdown(
    '<div class="subtle">Understand pedestrian movement, identities and activity across a street scene.</div>',
    unsafe_allow_html=True,
)

st.write("")


# =========================================================
# OVERVIEW
# =========================================================

if page == "Overview":

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        show_metric(
            "TRACKED IDENTITIES",
            f"{unique_ids:,}" if not events.empty else "—",
            "Unique identities in event log",
        )

    with c2:
        show_metric(
            "RECORDED EVENTS",
            f"{len(events):,}" if not events.empty else "—",
            "Events generated by the pipeline",
        )

    with c3:
        show_metric(
            "VIDEO DURATION",
            f"{duration:.1f}s" if duration is not None else "—",
            "Processed street-scene video",
        )

    with c4:
        show_metric(
            "EVENT CATEGORIES",
            str(len(event_counts)),
            "Distinct event types",
        )

    st.write("")

    left, right = st.columns([1.7, 1], gap="large")

    with left:
        st.markdown(
            '<div class="section-kicker">PEDESTRIAN TRACKING</div>',
            unsafe_allow_html=True,
        )
        st.subheader("Street Scene Playback")

        if video_path:
            st.video(str(video_path))
            st.caption(f"Video source: {video_path.name}")
        else:
            st.error("No processed video found in output/.")

    with right:
        st.markdown(
            '<div class="section-kicker">EVENT INTELLIGENCE</div>',
            unsafe_allow_html=True,
        )
        st.subheader("Event Distribution")

        if not event_counts.empty:
            pie_data = (
                event_counts.rename_axis("Event")
                .reset_index(name="Count")
            )

            fig = px.pie(
                pie_data,
                names="Event",
                values="Count",
                hole=.68,
                color_discrete_sequence=[
                    "#45d6ad", "#5b8def", "#f5b85b", "#a78bfa"
                ],
            )

            fig.update_traces(
                textposition="inside",
                textinfo="percent",
                marker={"line": {"color": "#080e18", "width": 3}},
            )

            chart_style(fig, 320)

            fig.update_layout(
                showlegend=True,
                legend={
                    "orientation": "h",
                    "y": -0.15,
                    "bgcolor": "rgba(0,0,0,0)",
                },
            )

            st.plotly_chart(fig, width='stretch')
        else:
            st.info("No event data found.")

    st.write("")

    a, b = st.columns(2, gap="large")

    with a:
        st.markdown(
            '<div class="section-kicker">BEHAVIOUR ANALYTICS</div>',
            unsafe_allow_html=True,
        )
        st.subheader("Observed Activities")

        if not action_counts.empty:
            activity = (
                action_counts.rename_axis("Activity")
                .reset_index(name="Count")
                .sort_values("Count")
            )

            fig = px.bar(
                activity,
                x="Count",
                y="Activity",
                orientation="h",
                text="Count",
                color_discrete_sequence=["#45d6ad"],
            )

            fig.update_traces(textposition="outside", cliponaxis=False)
            chart_style(fig, 300)
            fig.update_layout(showlegend=False)

            st.plotly_chart(fig, width='stretch')
        else:
            st.info("No activity column is available.")

    with b:
        st.markdown(
            '<div class="section-kicker">IDENTITY ANALYTICS</div>',
            unsafe_allow_html=True,
        )
        st.subheader("Most Active Pedestrians")

        if track_col and not events.empty:
            identity_data = (
                events[track_col]
                .astype(str)
                .value_counts()
                .head(10)
                .rename_axis("Person ID")
                .reset_index(name="Events")
            )

            fig = px.bar(
                identity_data,
                x="Person ID",
                y="Events",
                text="Events",
                color_discrete_sequence=["#5b8def"],
            )

            fig.update_traces(textposition="outside", cliponaxis=False)
            chart_style(fig, 300)
            fig.update_layout(showlegend=False)

            st.plotly_chart(fig, width='stretch')
        else:
            st.info("No person ID data available.")

    st.write("")

    st.markdown(
        '<div class="section-kicker">RECENT ACTIVITY</div>',
        unsafe_allow_html=True,
    )
    st.subheader("Latest Event Records")

    if not events.empty:
        render_html_table(events.tail(8).iloc[::-1])
    else:
        st.info("No event records found.")


# =========================================================
# EVENT EXPLORER
# =========================================================

elif page == "Event Explorer":

    st.markdown(
        '<div class="section-kicker">EVENT INVESTIGATION</div>',
        unsafe_allow_html=True,
    )
    st.subheader("Explore Pedestrian Events")

    if events.empty:
        st.info("No clean event data available.")
    else:
        filtered = events.copy()

        f1, f2, f3 = st.columns(3)

        if event_col:
            options = sorted(
                filtered[event_col].dropna().astype(str).unique()
            )
            selected = f1.multiselect(
                "Event type", options, default=options
            )
            filtered = filtered[
                filtered[event_col].astype(str).isin(selected)
            ]

        if track_col:
            options = sorted(
                filtered[track_col].dropna().astype(str).unique()
            )
            selected_ids = f2.multiselect("Person ID", options)
            if selected_ids:
                filtered = filtered[
                    filtered[track_col].astype(str).isin(selected_ids)
                ]

        if action_col:
            options = sorted(
                filtered[action_col].dropna().astype(str).unique()
            )
            selected_actions = f3.multiselect("Activity", options)
            if selected_actions:
                filtered = filtered[
                    filtered[action_col].astype(str).isin(selected_actions)
                ]

        st.caption(
            f"Showing {len(filtered):,} of {len(events):,} records"
        )

        render_html_table(filtered.head(300))

        st.download_button(
            "Download filtered CSV",
            filtered.to_csv(index=False).encode("utf-8"),
            file_name="crowdvision_filtered_events.csv",
            mime="text/csv",
        )


# =========================================================
# ABOUT
# =========================================================

elif page == "About the System":

    st.markdown(
        '<div class="section-kicker">TECHNOLOGY OVERVIEW</div>',
        unsafe_allow_html=True,
    )
    st.subheader("How CrowdVision Works")

    stages = [
        ("01", "Person Detection", "YOLO11 pose model detects people in video frames."),
        ("02", "Multi-Object Tracking", "ByteTrack associates detections across frames."),
        ("03", "Identity Stabilization", "The ID stitching module helps reconnect fragmented tracks."),
        ("04", "Movement Analytics", "Motion, activities and area transitions are analysed."),
        ("05", "Event Logging", "Structured events are saved for analysis and visualization."),
    ]

    for number, title, description in stages:
        st.markdown(f"""
        <div style="
            background:#101b2a;
            border:1px solid rgba(69,214,173,.17);
            border-radius:12px;
            padding:16px 20px;
            margin-bottom:12px;
        ">
            <span style="color:#45d6ad;font-weight:700;">{number}</span>
            <span style="font-size:18px;font-weight:700;margin-left:12px;">{title}</span>
            <p style="color:#91a0b5;margin:8px 0 0 32px;">{description}</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.subheader("Project Artifacts")

    artifact_data = [
        ("Processed video", video_path.name if video_path else "Not found"),
        ("Clean event CSV", "Available" if CSV_PATH.exists() else "Not found"),
        ("Clean event JSON", "Available" if JSON_PATH.exists() else "Not found"),
    ]

    render_html_table(
        pd.DataFrame(artifact_data, columns=["Artifact", "Status"])
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")
st.markdown(
    '<div class="subtle" style="text-align:center">'
    'CROWDVISION ANALYTICS · AI-POWERED PEDESTRIAN TRACKING'
    '</div>',
    unsafe_allow_html=True,
)
