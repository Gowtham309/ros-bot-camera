"""
Dark Robotics Workstation Theme & QSS Stylesheet.

Color Palette:
- Main Background:    #0B0F14
- Sidebar:            #101720
- Cards & Panels:     #151D27
- Elevated Panels:    #1B2633
- Borders & Dividers: #273444
- Text Primary:       #F1F5F9
- Text Secondary:     #94A3B8
- Text Muted:         #64748B

Accent Colors:
- Cyan (Primary):     #22D3EE
- Blue (Metrics):     #3B82F6
- Green (Healthy):    #22C55E
- Amber (Warning):    #F59E0B
- Red (Alert/Drop):   #EF4444
"""

COLOR_MAIN_BG = "#0B0F14"
COLOR_SIDEBAR_BG = "#101720"
COLOR_CARD_BG = "#151D27"
COLOR_ELEVATED_BG = "#1B2633"
COLOR_BORDER = "#273444"

COLOR_TEXT_PRIMARY = "#F1F5F9"
COLOR_TEXT_SECONDARY = "#94A3B8"
COLOR_TEXT_MUTED = "#64748B"

COLOR_CYAN = "#22D3EE"
COLOR_BLUE = "#3B82F6"
COLOR_GREEN = "#22C55E"
COLOR_AMBER = "#F59E0B"
COLOR_RED = "#EF4444"

FONT_SANS = "Segoe UI, Inter, -apple-system, sans-serif"
FONT_MONO = "Consolas, 'Roboto Mono', 'Courier New', monospace"


WORKSTATION_STYLESHEET = f"""
/* Global Reset */
QMainWindow, QDialog, QWidget {{
    background-color: {COLOR_MAIN_BG};
    color: {COLOR_TEXT_PRIMARY};
    font-family: {FONT_SANS};
    font-size: 13px;
}}

/* Top Navigation Bar */
#TopNavBar {{
    background-color: {COLOR_SIDEBAR_BG};
    border-bottom: 1px solid {COLOR_BORDER};
    min-height: 52px;
    max-height: 52px;
    padding: 0 16px;
}}

/* Sidebar Navigation */
#Sidebar {{
    background-color: {COLOR_SIDEBAR_BG};
    border-right: 1px solid {COLOR_BORDER};
    min-width: 210px;
    max-width: 210px;
}}

/* Sidebar Navigation Buttons */
QPushButton.nav-btn {{
    background-color: transparent;
    color: {COLOR_TEXT_SECONDARY};
    text-align: left;
    padding: 11px 16px;
    border: none;
    border-left: 3px solid transparent;
    font-size: 13px;
    font-weight: 500;
}}

QPushButton.nav-btn:hover {{
    background-color: {COLOR_CARD_BG};
    color: {COLOR_TEXT_PRIMARY};
}}

QPushButton.nav-btn:checked {{
    background-color: {COLOR_ELEVATED_BG};
    color: {COLOR_CYAN};
    border-left: 3px solid {COLOR_CYAN};
    font-weight: 600;
}}

/* Cards and Panels */
QFrame.card-panel {{
    background-color: {COLOR_CARD_BG};
    border: 1px solid {COLOR_BORDER};
    border-radius: 8px;
}}

QFrame.card-panel-elevated {{
    background-color: {COLOR_ELEVATED_BG};
    border: 1px solid {COLOR_BORDER};
    border-radius: 8px;
}}

/* Panel Header Labels */
QLabel.panel-title {{
    color: {COLOR_CYAN};
    font-size: 13px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}}

QLabel.panel-subtitle {{
    color: {COLOR_TEXT_SECONDARY};
    font-size: 11px;
}}

/* Status Badges */
QLabel.badge-connected {{
    background-color: rgba(34, 197, 94, 0.15);
    color: {COLOR_GREEN};
    border: 1px solid {COLOR_GREEN};
    border-radius: 4px;
    padding: 3px 8px;
    font-weight: 600;
    font-size: 11px;
}}

QLabel.badge-warning {{
    background-color: rgba(245, 158, 11, 0.15);
    color: {COLOR_AMBER};
    border: 1px solid {COLOR_AMBER};
    border-radius: 4px;
    padding: 3px 8px;
    font-weight: 600;
    font-size: 11px;
}}

QLabel.badge-disconnected {{
    background-color: rgba(239, 68, 68, 0.15);
    color: {COLOR_RED};
    border: 1px solid {COLOR_RED};
    border-radius: 4px;
    padding: 3px 8px;
    font-weight: 600;
    font-size: 11px;
}}

/* Action Buttons */
QPushButton.action-btn {{
    background-color: {COLOR_ELEVATED_BG};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_BORDER};
    border-radius: 6px;
    padding: 8px 16px;
    font-weight: 500;
}}

QPushButton.action-btn:hover {{
    background-color: #223041;
    border-color: {COLOR_CYAN};
    color: {COLOR_CYAN};
}}

QPushButton.action-btn:pressed {{
    background-color: {COLOR_CARD_BG};
}}

QPushButton.primary-btn {{
    background-color: rgba(34, 211, 238, 0.15);
    color: {COLOR_CYAN};
    border: 1px solid {COLOR_CYAN};
    border-radius: 6px;
    padding: 8px 16px;
    font-weight: 600;
}}

QPushButton.primary-btn:hover {{
    background-color: rgba(34, 211, 238, 0.25);
}}

QPushButton.danger-btn {{
    background-color: rgba(239, 68, 68, 0.15);
    color: {COLOR_RED};
    border: 1px solid {COLOR_RED};
    border-radius: 6px;
    padding: 8px 16px;
    font-weight: 600;
}}

/* Sliders */
QSlider::groove:horizontal {{
    height: 4px;
    background: {COLOR_BORDER};
    border-radius: 2px;
}}

QSlider::sub-page:horizontal {{
    background: {COLOR_CYAN};
    border-radius: 2px;
}}

QSlider::handle:horizontal {{
    background: {COLOR_TEXT_PRIMARY};
    border: 2px solid {COLOR_CYAN};
    width: 14px;
    margin-top: -5px;
    margin-bottom: -5px;
    border-radius: 7px;
}}

QSlider::handle:horizontal:hover {{
    background: {COLOR_CYAN};
}}

/* Checkboxes */
QCheckBox {{
    color: {COLOR_TEXT_PRIMARY};
    spacing: 8px;
}}

QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid {COLOR_BORDER};
    background-color: {COLOR_ELEVATED_BG};
}}

QCheckBox::indicator:checked {{
    background-color: {COLOR_CYAN};
    border-color: {COLOR_CYAN};
}}

/* Tables */
QTableWidget, QTableView {{
    background-color: {COLOR_CARD_BG};
    border: 1px solid {COLOR_BORDER};
    border-radius: 6px;
    gridline-color: #1E2836;
    color: {COLOR_TEXT_PRIMARY};
    font-family: {FONT_MONO};
    font-size: 12px;
}}

QHeaderView::section {{
    background-color: {COLOR_ELEVATED_BG};
    color: {COLOR_TEXT_SECONDARY};
    padding: 6px;
    border: none;
    border-right: 1px solid {COLOR_BORDER};
    border-bottom: 1px solid {COLOR_BORDER};
    font-family: {FONT_SANS};
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
}}

QTableWidget::item:selected {{
    background-color: rgba(34, 211, 238, 0.2);
    color: {COLOR_TEXT_PRIMARY};
}}

/* Combo Boxes */
QComboBox {{
    background-color: {COLOR_ELEVATED_BG};
    border: 1px solid {COLOR_BORDER};
    border-radius: 6px;
    padding: 6px 12px;
    color: {COLOR_TEXT_PRIMARY};
}}

QComboBox:hover {{
    border-color: {COLOR_CYAN};
}}

QComboBox::drop-down {{
    border: none;
    width: 20px;
}}

QComboBox QAbstractItemView {{
    background-color: {COLOR_CARD_BG};
    border: 1px solid {COLOR_BORDER};
    color: {COLOR_TEXT_PRIMARY};
    selection-background-color: {COLOR_ELEVATED_BG};
    selection-color: {COLOR_CYAN};
}}

/* Scrollbars */
QScrollBar:vertical {{
    background: {COLOR_SIDEBAR_BG};
    width: 8px;
    margin: 0;
}}

QScrollBar::handle:vertical {{
    background: {COLOR_BORDER};
    min-height: 20px;
    border-radius: 4px;
}}

QScrollBar::handle:vertical:hover {{
    background: {COLOR_TEXT_MUTED};
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}

/* Monospace Telemetry Readouts */
.mono-readout {{
    font-family: {FONT_MONO};
    font-size: 12px;
    color: {COLOR_CYAN};
}}
"""

