"""
styles.py — Thème visuel de l'application VisionAI
"""

COLORS = {
    'bg':       '#0a0a0f',
    'surface':  '#12121a',
    'surface2': '#1a1a26',
    'border':   'rgba(255,255,255,0.08)',
    'border2':  'rgba(255,255,255,0.18)',
    'accent':   '#00e5a0',
    'accent2':  '#0099ff',
    'text':     '#f0f0f8',
    'muted':    'rgba(240,240,248,0.45)',
    'danger':   '#ff4560',
    'warn':     '#ffb347',
}

APP_STYLE = f"""
QMainWindow, QWidget {{
    background-color: {COLORS['bg']};
    color: {COLORS['text']};
    font-family: 'Segoe UI', 'SF Pro Display', sans-serif;
    font-size: 14px;
}}

QPushButton {{
    background: transparent;
    color: {COLORS['text']};
    border: 1px solid {COLORS['border2']};
    border-radius: 8px;
    padding: 8px 18px;
    font-size: 13px;
    font-weight: 600;
}}

QPushButton:hover {{
    background: {COLORS['surface2']};
    border-color: {COLORS['accent']};
}}

QPushButton:pressed {{
    background: {COLORS['surface']};
}}

QPushButton:disabled {{
    color: rgba(240,240,248,0.25);
    border-color: rgba(255,255,255,0.06);
}}

QPushButton#primary {{
    background: {COLORS['accent']};
    color: #000;
    border: none;
}}

QPushButton#primary:hover {{
    background: #00ccaa;
}}

QSlider::groove:horizontal {{
    height: 4px;
    background: {COLORS['surface2']};
    border-radius: 2px;
}}

QSlider::handle:horizontal {{
    background: {COLORS['accent']};
    width: 16px;
    height: 16px;
    margin: -6px 0;
    border-radius: 8px;
}}

QSlider::sub-page:horizontal {{
    background: {COLORS['accent']};
    border-radius: 2px;
}}

QScrollBar:vertical {{
    background: {COLORS['surface']};
    width: 6px;
    border-radius: 3px;
}}

QScrollBar::handle:vertical {{
    background: {COLORS['surface2']};
    border-radius: 3px;
    min-height: 20px;
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}

QStatusBar {{
    font-size: 12px;
    padding: 4px 12px;
}}

QTabWidget::tab-bar {{
    alignment: left;
}}
"""
