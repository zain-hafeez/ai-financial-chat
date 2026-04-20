# src/ui/components.py
"""
UI Component Helpers — FinanceGPT
===================================
Pure functions that transform pipeline results into displayable formats.
Kept separate from app.py so they can be unit-tested without Gradio.

Functions:
  build_chart(raw_result, query_type, question) -> go.Figure | None
  format_table(raw_result)                      -> pd.DataFrame | None
  format_status(result_dict, elapsed)           -> str
  format_sql_display(result_dict)               -> str
  build_chat_message(result_dict)               -> str
"""

import logging
import pandas as pd
import plotly.graph_objects as go
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Chart Builder
# ---------------------------------------------------------------------------

def build_chart(
    raw_result: Any,
    query_type: str,
    question: str,
    wants_chart: bool = False,
) -> go.Figure | None:
    """
    Build a Plotly chart from the pipeline's raw_result.

    Decision logic (in order):
    1. If raw_result is None or empty → no chart
    2. If error occurred → no chart
    3. Determine if data is actually chartable (right shape, enough rows)
    4. If user explicitly asked for chart (wants_chart=True) → attempt chart
       even if it wasn't going to be auto-generated
    5. If user did NOT ask for chart → only chart multi-row comparison data
       (e.g. sales by region = useful chart, single number = no chart)

    Args:
        raw_result:   The raw data from SQL or stats engine
        query_type:   'sql' or 'stats'
        question:     The user's original question (used for chart title)
        wants_chart:  True if user's question contained chart intent keywords
    """
    if raw_result is None:
        return None

    try:
        # ── Normalize raw_result ──────────────────────────────────────────────
        # The SQL engine returns a string like "[('North', 955.0), ...]"
        # We need to parse it back into a Python list for processing.
        data = _parse_raw_result(raw_result)

        if data is None:
            return None

        # ── Determine chartability ────────────────────────────────────────────
        chart_info = _analyze_data_for_chart(data)

        # If data simply cannot be charted (single scalar, wrong shape) → stop
        if not chart_info['chartable']:
            return None

        # ── Apply intent gate ─────────────────────────────────────────────────
        # If user didn't ask for a chart AND data is not multi-row comparison,
        # don't auto-generate a chart. Respect the user's intent.
        if not wants_chart and not chart_info['auto_chart']:
            return None

        # ── Build the chart ───────────────────────────────────────────────────
        return _build_figure(chart_info, question)

    except Exception as e:
        logger.warning("[chart] Could not build chart: %s", e)
        return None


def _parse_raw_result(raw_result: Any) -> Any:
    """
    Normalize raw_result into a Python object we can work with.

    SQL engine returns a string representation. Stats engine returns
    actual Python objects (list, dict, float, etc.)
    """
    if raw_result is None:
        return None

    # Already a list or dict (stats engine output)
    if isinstance(raw_result, (list, dict, int, float)):
        return raw_result

    # String from SQL engine — parse it
    if isinstance(raw_result, str):
        raw_result = raw_result.strip()
        if not raw_result or raw_result in ('[]', 'None', ''):
            return None
        try:
            import ast
            parsed = ast.literal_eval(raw_result)
            return parsed
        except (ValueError, SyntaxError):
            return None

    return None


def _analyze_data_for_chart(data: Any) -> dict:
    """
    Analyzes the data and returns a chart specification dict.

    Returns:
        {
            'chartable': bool,    — can this data be charted at all?
            'auto_chart': bool,   — should this be auto-charted (even without explicit request)?
            'chart_type': str,    — 'bar', 'line', 'none'
            'labels': list,       — x-axis labels (for bar charts)
            'values': list,       — y-axis values
        }

    auto_chart=True means: even without explicit chart request, this data
    is multi-row comparison data that benefits from visualization.
    Example: sales by region (5 rows) → auto_chart=True
    Example: single total value → auto_chart=False
    """
    no_chart = {'chartable': False, 'auto_chart': False, 'chart_type': 'none', 'labels': [], 'values': []}

    # ── List result (SQL multi-row or stats list) ─────────────────────────────
    if isinstance(data, list):
        if len(data) == 0:
            return no_chart

        first = data[0]

        # Single-value tuple: [(4065.0,)] — this is a scalar, not chartable
        if isinstance(first, tuple) and len(first) == 1:
            return no_chart

        # Two-column result: [('North', 955.0), ('South', 800.0), ...]
        # This is the classic "label + value" pattern — perfect for bar charts
        if isinstance(first, tuple) and len(first) == 2:
            # Critical check: first column must be a string label,
            # second column must be numeric.
            # This prevents [('347588640', '316929895')] from being charted.
            # Filter out None rows before processing
            clean_rows = [
                row for row in data
                if row[0] is not None and row[1] is not None
            ]
            if len(clean_rows) < 2:
                return no_chart
            labels = [str(row[0]) for row in clean_rows]
            values_raw = [row[1] for row in clean_rows]

            # Check column 1 is string-like (labels)
            has_string_labels = any(isinstance(l, str) for l in labels)
            # Check column 2 is numeric
            try:
                values = [float(v) for v in values_raw]
                has_numeric_values = True
            except (TypeError, ValueError):
                has_numeric_values = False

            if not has_string_labels or not has_numeric_values:
                return no_chart

            # Minimum 2 rows — a chart with 1 bar is useless
            if len(data) < 2:
                return no_chart

            # Multi-row comparison data → auto_chart=True
            # Single-row → only chart if user explicitly asked
            auto = len(data) >= 3

            return {
                'chartable': True,
                'auto_chart': auto,
                'chart_type': 'bar',
                'labels': [str(l) for l in labels],
                'values': values,
            }

        # Flat list of numbers (e.g. moving average [216.6, 193.3, ...])
        # These are time-series values — line chart is appropriate
        if isinstance(first, (int, float)):
            if len(data) < 2:
                return no_chart
            try:
                values = [float(v) for v in data]
            except (TypeError, ValueError):
                return no_chart

            return {
                'chartable': True,
                'auto_chart': True,   # Moving averages and trends always benefit from a chart
                'chart_type': 'line',
                'labels': list(range(1, len(values) + 1)),
                'values': values,
            }

        return no_chart

    # ── Dict result (stats engine) ────────────────────────────────────────────
    # e.g. {'January': 136060, 'February': 365200, ...}
    if isinstance(data, dict):
        if len(data) < 2:
            return no_chart
        try:
            labels = list(data.keys())
            values = [float(v) for v in data.values()]
        except (TypeError, ValueError):
            return no_chart

        return {
            'chartable': True,
            'auto_chart': len(data) >= 3,
            'chart_type': 'bar',
            'labels': [str(l) for l in labels],
            'values': values,
        }

    return no_chart


def _build_figure(chart_info: dict, question: str) -> go.Figure | None:
    """
    Builds the actual Plotly Figure from the analyzed chart specification.
    Separated from analysis so each function has one job.
    """
    chart_type = chart_info['chart_type']
    labels = chart_info['labels']
    values = chart_info['values']

    if chart_type == 'bar':
        fig = go.Figure(go.Bar(
            x=labels,
            y=values,
            marker_color='#4F8EF7',
            text=[f'{v:,.2f}' for v in values],
            textposition='auto',
        ))
        fig.update_layout(
            title=_truncate(question, 60),
            xaxis_title='Category',
            yaxis_title='Value',
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(family='Inter, sans-serif', size=13),
            margin=dict(l=40, r=40, t=60, b=40),
        )
        return fig

    if chart_type == 'line':
        fig = go.Figure(go.Scatter(
            x=labels,
            y=values,
            mode='lines+markers',
            line=dict(color='#4F8EF7', width=2),
            marker=dict(size=6),
        ))
        fig.update_layout(
            title=_truncate(question, 60),
            xaxis_title='Period',
            yaxis_title='Value',
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(family='Inter, sans-serif', size=13),
            margin=dict(l=40, r=40, t=60, b=40),
        )
        return fig

    return None

# ---------------------------------------------------------------------------
# Table Formatter
# ---------------------------------------------------------------------------

def format_table(raw_result: Any) -> pd.DataFrame | None:
    """
    Convert raw_result into a pandas DataFrame for Gradio's Dataframe component.

    Returns None if the result is a single scalar (nothing to tabulate).
    """
    if raw_result is None:
        return None

    try:
        # List of tuples from SQL engine
        if isinstance(raw_result, list) and len(raw_result) > 0:
            first = raw_result[0]

            # Single value — not worth a table
            if isinstance(first, tuple) and len(first) == 1:
                return None

            # Multi-column tuples → DataFrame
            if isinstance(first, tuple):
                col_count = len(first)
                columns = [f'Column {i+1}' for i in range(col_count)]
                return pd.DataFrame(raw_result, columns=columns)

            # Flat list of numbers (e.g. moving average)
            return pd.DataFrame(raw_result, columns=['Value'])

        # Dict result from stats engine
        if isinstance(raw_result, dict):
            return pd.DataFrame(
                list(raw_result.items()),
                columns=['Metric', 'Value']
            )

        # Single scalar — not tabular
        return None

    except Exception as e:
        logger.warning("[table] Could not format table: %s", e)
        return None


# ---------------------------------------------------------------------------
# Status Formatter
# ---------------------------------------------------------------------------

def format_status(result: dict, elapsed: float) -> str:
    """
    Build a one-line status string shown below the chat.

    Example outputs:
      "✅  SQL engine  |  ⚡ Cached  |  0.003s"
      "✅  Stats engine  |  🔄 Fresh query  |  4.21s"
      "❌  Error  |  3.10s"
    """
    if result.get('error'):
        return f"❌  Error  |  {elapsed:.2f}s"

    engine = '📊 SQL engine' if result.get('query_type') == 'sql' else '📈 Stats engine'
    cache_str = '⚡ Cached' if result.get('cached') else '🔄 Fresh query'
    return f"✅  {engine}  |  {cache_str}  |  {elapsed:.2f}s"


# ---------------------------------------------------------------------------
# SQL / Code Display Formatter
# ---------------------------------------------------------------------------

def format_sql_display(result: dict) -> str:
    """
    Return the generated SQL or stats code for display in the UI.
    Shown in a code block so users can see what was run.
    """
    if result.get('sql_query'):
        return f"```sql\n{result['sql_query']}\n```"
    if result.get('stats_code'):
        return f"```python\n{result['stats_code']}\n```"
    return '_No query generated_'


# ---------------------------------------------------------------------------
# Chat Message Builder
# ---------------------------------------------------------------------------

def build_chat_message(result: dict) -> str:
    """
    Build the assistant's chat message from a pipeline result.

    This is what appears in the Gradio Chatbot component as the
    bot's reply. It combines the explanation with any scalar result.
    """
    if result.get('error'):
        error = result.get('error', 'Unknown error')
        return f"❌ I wasn't able to answer that question.\n\n**Error:** {error}"

    explanation = result.get('explanation', '').strip()
    raw = result.get('raw_result')

    # If raw result is a single scalar, include it prominently
    if isinstance(raw, (int, float)):
        return f"**{raw:,.4g}**\n\n{explanation}"

    # Single-value tuple from SQL: [(4065.0,)]
    if isinstance(raw, list) and len(raw) == 1:
        if isinstance(raw[0], tuple) and len(raw[0]) == 1:
            val = raw[0][0]
            if isinstance(val, (int, float)):
                return f"**{val:,.4g}**\n\n{explanation}"

    return explanation


# ---------------------------------------------------------------------------
# Private Helpers
# ---------------------------------------------------------------------------

def _truncate(text: str, max_len: int) -> str:
    """Truncate text for chart titles."""
    return text if len(text) <= max_len else text[:max_len - 3] + '...'
    