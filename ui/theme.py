"""Lightroom / Photo Mechanic inspired Dark Mode palette & QSS stylesheet for PickLab."""

COLORS = {
    "bg_app": "#16171A",
    "bg_panel": "#1E2025",
    "bg_card": "#252830",
    "bg_card_hover": "#2D313B",
    "bg_input": "#1A1C21",
    "border": "#323642",
    "border_focus": "#4C8BF5",
    "text_primary": "#ECEFF4",
    "text_secondary": "#9BA3B4",
    "text_muted": "#6B7280",
    "accent": "#3B82F6",
    "accent_hover": "#2563EB",
    "success": "#22C55E",
    "success_hover": "#16A34A",
    "danger": "#EF4444",
    "danger_hover": "#DC2626",
    "warning": "#F59E0B",
    "gold": "#EAB308",
}

DARK_STYLESHEET = f"""
QMainWindow, QDialog {{
    background-color: {COLORS['bg_app']};
    color: {COLORS['text_primary']};
    font-family: "Segoe UI", "SF Pro Text", "Helvetica Neue", Arial, sans-serif;
    font-size: 13px;
}}

QWidget {{
    color: {COLORS['text_primary']};
}}

QFrame#Sidebar {{
    background-color: {COLORS['bg_panel']};
    border-right: 1px solid {COLORS['border']};
}}

QFrame#Card {{
    background-color: {COLORS['bg_panel']};
    border: 1px solid {COLORS['border']};
    border-radius: 10px;
}}

QFrame#Toolbar {{
    background-color: {COLORS['bg_panel']};
    border-bottom: 1px solid {COLORS['border']};
}}

QLabel#Title {{
    font-size: 20px;
    font-weight: 700;
    color: {COLORS['text_primary']};
}}

QLabel#Subtitle {{
    font-size: 13px;
    color: {COLORS['text_secondary']};
}}

QLabel#SectionHeader {{
    font-size: 14px;
    font-weight: 600;
    color: {COLORS['text_primary']};
}}

QLabel#Badge {{
    background-color: {COLORS['bg_card']};
    border: 1px solid {COLORS['border']};
    border-radius: 6px;
    padding: 4px 10px;
    font-weight: 600;
    color: {COLORS['text_primary']};
}}

QLineEdit, QComboBox {{
    background-color: {COLORS['bg_input']};
    border: 1px solid {COLORS['border']};
    border-radius: 6px;
    padding: 6px 10px;
    color: {COLORS['text_primary']};
    selection-background-color: {COLORS['accent']};
}}

QComboBox QAbstractItemView {{
    background-color: {COLORS['bg_panel']};
    border: 1px solid {COLORS['border']};
    color: {COLORS['text_primary']};
    selection-background-color: {COLORS['accent']};
}}

QLineEdit:focus {{
    border: 1px solid {COLORS['border_focus']};
}}

QPushButton {{
    background-color: {COLORS['bg_card']};
    border: 1px solid {COLORS['border']};
    border-radius: 6px;
    padding: 7px 14px;
    color: {COLORS['text_primary']};
    font-weight: 500;
}}

QPushButton:hover {{
    background-color: {COLORS['bg_card_hover']};
    border-color: #464C5E;
}}

QPushButton:pressed {{
    background-color: #1F2229;
}}

QPushButton:disabled {{
    background-color: #1C1E23;
    color: {COLORS['text_muted']};
    border-color: #262932;
}}

QPushButton#PrimaryButton {{
    background-color: {COLORS['accent']};
    border: 1px solid {COLORS['accent']};
    color: #FFFFFF;
    font-weight: 600;
}}

QPushButton#PrimaryButton:hover {{
    background-color: {COLORS['accent_hover']};
    border-color: {COLORS['accent_hover']};
}}

QPushButton#PrimaryButton:disabled {{
    background-color: #253552;
    border-color: #253552;
    color: #7D8DA8;
}}

QPushButton#DangerButton {{
    background-color: {COLORS['danger']};
    border: 1px solid {COLORS['danger']};
    color: #FFFFFF;
    font-weight: 600;
}}

QPushButton#DangerButton:hover {{
    background-color: {COLORS['danger_hover']};
}}

QPushButton#SuccessButton {{
    background-color: {COLORS['success']};
    border: 1px solid {COLORS['success']};
    color: #0B140E;
    font-weight: 600;
}}

QPushButton#SuccessButton:hover {{
    background-color: {COLORS['success_hover']};
    color: #FFFFFF;
}}

QPushButton#NavButton {{
    text-align: left;
    padding: 11px 14px;
    border: none;
    border-radius: 8px;
    background-color: transparent;
    color: {COLORS['text_secondary']};
    font-size: 13px;
    font-weight: 500;
}}

QPushButton#NavButton:hover {{
    background-color: {COLORS['bg_card']};
    color: {COLORS['text_primary']};
}}

QPushButton#NavButton[active="true"] {{
    background-color: #253552;
    color: #FFFFFF;
    font-weight: 600;
    border-left: 3px solid {COLORS['accent']};
}}

QCheckBox, QRadioButton {{
    spacing: 8px;
    color: {COLORS['text_primary']};
}}

QProgressBar {{
    background-color: {COLORS['bg_input']};
    border: 1px solid {COLORS['border']};
    border-radius: 6px;
    text-align: center;
    height: 20px;
    color: {COLORS['text_primary']};
    font-weight: 600;
}}

QProgressBar::chunk {{
    background-color: {COLORS['accent']};
    border-radius: 5px;
}}

QSlider::groove:horizontal {{
    height: 6px;
    background: {COLORS['bg_input']};
    border: 1px solid {COLORS['border']};
    border-radius: 3px;
}}

QSlider::handle:horizontal {{
    background: {COLORS['accent']};
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}}

QListView {{
    background-color: {COLORS['bg_app']};
    border: none;
    outline: none;
}}

QScrollBar:vertical {{
    background: {COLORS['bg_app']};
    width: 10px;
    margin: 0;
}}

QScrollBar::handle:vertical {{
    background: #3A3F4D;
    min-height: 32px;
    border-radius: 5px;
}}

QScrollBar::handle:vertical:hover {{
    background: #4E5568;
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}

QStatusBar {{
    background-color: {COLORS['bg_panel']};
    border-top: 1px solid {COLORS['border']};
    color: {COLORS['text_secondary']};
}}
"""
