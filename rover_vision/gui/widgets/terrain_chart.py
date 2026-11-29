"""
Terrain Semantic Distribution Bar Chart Widget.
Displays real-time area proportions, domain badges, top 3 predictions, and color badges.
"""

from typing import Dict, Optional
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QScrollArea,
)
from ..styles import (
    COLOR_CARD_BG,
    COLOR_BORDER,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    COLOR_CYAN,
    COLOR_GREEN,
    FONT_MONO,
)
from ...segmentation.terrain_segmenter import (
    TERRAIN_CLASSES,
    DEFAULT_CLASS_COLORS,
    get_display_name,
    is_indoor,
)


class TerrainChartWidget(QWidget):
    """Horizontal proportion bars with domain tags and top 3 predictions for terrain classification."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.layout.setSpacing(6)

        # 1. Dominant Summary Label
        self.summary_label = QLabel("Dominant: -- (0.0%) | Conf: --")
        self.summary_label.setStyleSheet(f"color: {COLOR_CYAN}; font-size: 11px; font-weight: 700;")
        self.layout.addWidget(self.summary_label)

        # 2. Top 3 Predictions Readout
        self.top3_label = QLabel("Top 3: Awaiting inference...")
        self.top3_label.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY}; font-family: {FONT_MONO}; font-size: 10px;")
        self.top3_label.setWordWrap(True)
        self.layout.addWidget(self.top3_label)

        # 3. Scrollable Container for All 19 Classes
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")

        self.rows_container = QWidget()
        self.rows_layout = QVBoxLayout(self.rows_container)
        self.rows_layout.setContentsMargins(0, 0, 4, 0)
        self.rows_layout.setSpacing(4)
        scroll.setWidget(self.rows_container)
        self.layout.addWidget(scroll, 1)

        self.row_widgets: Dict[str, Dict[str, QLabel]] = {}
        self._build_class_rows()

    def _build_class_rows(self):
        """Construct progress bars for each terrain class."""
        for cid, cname in TERRAIN_CLASSES.items():
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(6)

            # Color badge
            color_bgr = DEFAULT_CLASS_COLORS.get(cid, (128, 128, 128))
            color_hex = f"#{color_bgr[2]:02x}{color_bgr[1]:02x}{color_bgr[0]:02x}"

            badge = QLabel()
            badge.setFixedSize(10, 10)
            badge.setStyleSheet(f"background-color: {color_hex}; border-radius: 2px; border: 1px solid #475569;")
            row_layout.addWidget(badge)

            # Domain indicator tag: [IN] for indoor, [OUT] for outdoor, [?] for unknown
            if is_indoor(cname):
                domain_str = "IN"
                dom_color = "#38BDF8"
            elif cname == "unknown":
                domain_str = "?"
                dom_color = "#94A3B8"
            else:
                domain_str = "OUT"
                dom_color = "#4ADE80"

            dom_lbl = QLabel(domain_str)
            dom_lbl.setFixedWidth(24)
            dom_lbl.setStyleSheet(f"color: {dom_color}; font-family: {FONT_MONO}; font-size: 9px; font-weight: 600;")
            row_layout.addWidget(dom_lbl)

            # Display name label
            display_title = get_display_name(cname)
            name_lbl = QLabel(display_title)
            name_lbl.setFixedWidth(130)
            name_lbl.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY}; font-size: 10px;")
            name_lbl.setToolTip(display_title)
            row_layout.addWidget(name_lbl)

            # Bar
            bar = QProgressBar()
            bar.setFixedHeight(5)
            bar.setTextVisible(False)
            bar.setRange(0, 1000)
            bar.setValue(0)
            bar.setStyleSheet(f"""
                QProgressBar {{
                    background-color: #1E293B;
                    border: none;
                    border-radius: 2px;
                }}
                QProgressBar::chunk {{
                    background-color: {color_hex};
                    border-radius: 2px;
                }}
            """)
            row_layout.addWidget(bar, 1)

            # Percent label
            pct_lbl = QLabel("0.0%")
            pct_lbl.setFixedWidth(40)
            pct_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            pct_lbl.setStyleSheet(f"color: {COLOR_TEXT_PRIMARY}; font-family: {FONT_MONO}; font-size: 10px;")
            row_layout.addWidget(pct_lbl)

            self.rows_layout.addWidget(row)
            self.row_widgets[cname] = {
                "bar": bar,
                "pct": pct_lbl,
                "row": row,
            }

    def update_distribution(self, terrain_result):
        """Update proportion values, top 3 predictions, and dominant terrain summary."""
        if terrain_result is None:
            return

        dom_name = get_display_name(terrain_result.dominant_terrain)
        domain_tag = f"[{terrain_result.dominant_domain}]"
        self.summary_label.setText(
            f"Dominant: {domain_tag} {dom_name} ({terrain_result.dominant_proportion:.1%})  |  Conf: {terrain_result.mean_confidence:.2f}"
        )

        # Update Top 3 predictions text
        if len(terrain_result.top_predictions) > 0:
            top_strs = [
                f"{idx}. {get_display_name(c)} ({p:.0%}, cf:{cf:.2f})"
                for idx, (c, p, cf) in enumerate(terrain_result.top_predictions[:3], 1)
            ]
            self.top3_label.setText("Top 3: " + " | ".join(top_strs))
        else:
            self.top3_label.setText("Top 3: None")

        # Update proportion bars
        for cname, prop in terrain_result.class_proportions.items():
            if cname in self.row_widgets:
                w_dict = self.row_widgets[cname]
                w_dict["bar"].setValue(int(prop * 1000.0))
                w_dict["pct"].setText(f"{prop * 100.0:4.1f}%")
