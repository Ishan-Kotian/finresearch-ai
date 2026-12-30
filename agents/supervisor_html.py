"""One self-contained HTML file: report and charts. Prints cleanly to PDF."""

from html import escape

from markdown_it import MarkdownIt

from agents.supervisor_charts import render_svg
from agents.supervisor_report import render_report


STYLE = """
body { max-width: 760px; margin: 40px auto; padding: 0 20px;
  font: 16px/1.55 system-ui, -apple-system, "Segoe UI", Helvetica, Arial,
  sans-serif; color: #191919; background: #fff; }
h1 { font-size: 28px; line-height: 1.25; }
h2 { font-size: 20px; margin-top: 36px; }
table { border-collapse: collapse; width: 100%; font-size: 14px;
  font-variant-numeric: tabular-nums; }
th, td { border-bottom: 1px solid #e6e6e6; padding: 6px 10px 6px 0;
  text-align: left; vertical-align: top; }
li { margin: 4px 0; overflow-wrap: anywhere; }
a { color: #1757ac; }
svg { width: 100%; height: auto; margin: 8px 0 20px; }
@media print {
  body { margin: 0; max-width: none; font-size: 11pt; }
  svg, tr { break-inside: avoid; }
  h2 { break-after: avoid; }
}
"""


def render_html(response):
    markers = [f"CHART{index}HERE" for index in range(len(response.charts))]
    markdown = render_report(response, chart_blocks=markers)
    # Raw HTML stays disabled, so filing text can't add markup.
    body = (
        MarkdownIt("commonmark", {"html": False})
        .enable("table")
        .render(markdown)
    )
    for marker, chart in zip(markers, response.charts):
        body = body.replace(f"<p>{marker}</p>", render_svg(chart), 1)
    title = escape(response.request.question)
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width">'
        f"<title>{title}</title><style>{STYLE}</style></head>"
        f"<body>{body}</body></html>\n"
    )
