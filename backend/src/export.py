"""
export.py — Conversation export to PDF and Markdown formats
─────────────────────────────────────────────────────────────
Exports chat conversations with proper formatting, timestamps, and metadata.
Supports PDF (formatted nicely) and Markdown (easy to share/edit).
"""

import io
import logging
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


def export_conversation_to_markdown(
    session_title: str,
    messages: list[dict],
    model: str = "unknown",
) -> str:
    """
    Export conversation to Markdown format.
    
    Args:
        session_title: Title of the conversation
        messages: List of message dicts with role, content, created_at
        model: LLM model used
    
    Returns:
        Markdown string
    """
    lines = [
        f"# {session_title}",
        "",
        f"**Model:** {model}",
        f"**Exported:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "---",
        "",
    ]

    for msg in messages:
        role = msg.get("role", "unknown").upper()
        content = msg.get("content", "")
        created_at = msg.get("created_at", "")

        # Format timestamp
        timestamp = ""
        if created_at:
            try:
                dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                timestamp = dt.strftime("%H:%M:%S")
            except Exception:
                timestamp = ""

        # Header with role and time
        if timestamp:
            lines.append(f"### {role} _{timestamp}_")
        else:
            lines.append(f"### {role}")
        lines.append("")

        # Content (preserve formatting)
        lines.append(content)
        lines.append("")
        lines.append("---")
        lines.append("")

    return "\n".join(lines)


def export_conversation_to_pdf(
    session_title: str,
    messages: list[dict],
    model: str = "unknown",
) -> bytes:
    """
    Export conversation to PDF format using reportlab.
    
    Args:
        session_title: Title of the conversation
        messages: List of message dicts with role, content, created_at
        model: LLM model used
    
    Returns:
        PDF bytes
    """
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import inch
        from reportlab.lib.colors import HexColor
    except ImportError:
        logger.error("reportlab not installed; PDF export unavailable")
        raise ImportError("reportlab required for PDF export. Install with: pip install reportlab")

    # Create PDF in memory
    pdf_buffer = io.BytesIO()
    doc = SimpleDocTemplate(pdf_buffer, pagesize=letter, topMargin=0.5*inch, bottomMargin=0.5*inch)

    # Custom styles
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=HexColor('#1e293b'),
        spaceAfter=6,
        alignment=1,  # Center
    )
    subtitle_style = ParagraphStyle(
        'Subtitle',
        parent=styles['Normal'],
        fontSize=10,
        textColor=HexColor('#64748b'),
        spaceAfter=12,
    )
    user_style = ParagraphStyle(
        'UserMsg',
        parent=styles['Normal'],
        fontSize=11,
        textColor=HexColor('#0f172a'),
        leftIndent=20,
        spaceAfter=8,
        backColor=HexColor('#f1f5f9'),
        borderPadding=8,
    )
    assistant_style = ParagraphStyle(
        'AssistantMsg',
        parent=styles['Normal'],
        fontSize=11,
        textColor=HexColor('#1e293b'),
        leftIndent=20,
        spaceAfter=8,
        borderPadding=8,
    )

    # Build PDF content
    story = []

    # Title
    story.append(Paragraph(session_title, title_style))
    story.append(Spacer(1, 0.1*inch))

    # Metadata
    metadata_text = f"<b>Model:</b> {model} | <b>Exported:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    story.append(Paragraph(metadata_text, subtitle_style))
    story.append(Spacer(1, 0.2*inch))

    # Messages
    for i, msg in enumerate(messages):
        role = msg.get("role", "unknown").lower()
        content = msg.get("content", "")
        created_at = msg.get("created_at", "")

        # Escape HTML special chars
        content_escaped = (
            content.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
        )

        # Format timestamp
        timestamp = ""
        if created_at:
            try:
                dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                timestamp = dt.strftime("%H:%M:%S")
            except Exception:
                pass

        # Build message with role and timestamp
        if role == "user":
            prefix = f"<b>USER</b>"
            if timestamp:
                prefix += f" <font size=8 color='#64748b'>[{timestamp}]</font>"
            prefix += "<br/>"
            full_text = prefix + content_escaped
            story.append(Paragraph(full_text, user_style))
        else:
            prefix = f"<b>ASSISTANT</b>"
            if timestamp:
                prefix += f" <font size=8 color='#64748b'>[{timestamp}]</font>"
            prefix += "<br/>"
            full_text = prefix + content_escaped
            story.append(Paragraph(full_text, assistant_style))

        story.append(Spacer(1, 0.1*inch))

        # Page break every 5 messages to avoid crowding
        if (i + 1) % 5 == 0 and i < len(messages) - 1:
            story.append(PageBreak())

    # Build PDF
    doc.build(story)
    pdf_buffer.seek(0)
    return pdf_buffer.getvalue()
