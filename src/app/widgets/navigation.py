"""A left-edge semicircular navigation wheel of dark glass with a fingerprint hub."""
from math import cos, radians, sin, trunc

from PySide6.QtCore import QEasingCurve, QEvent, QPointF, QRectF, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import (
    QBrush, QLinearGradient, QPainter, QPainterPath, QPainterPathStroker, QPen, QRegion, QTransform,
)
from PySide6.QtWidgets import QAbstractButton, QApplication, QButtonGroup, QWidget

from src.app.motion import MotionClock
from src.app.text import TEXT
from src.app.theme import COLORS, DEPTH, LAYOUT, TYPE, color, font
from src.app.widgets.animated_logo import AnimatedLogo, FingerprintGeometry
from src.app.widgets.brand import paint_emblem_disc
from src.app.widgets.icons import paint_icon
from src.app.widgets.wheel_geometry import annular_sector, visible_wheel_sections


def material(rect: QRectF, bottom: str = COLORS.panel_bottom) -> QLinearGradient:
    gradient = QLinearGradient(rect.topLeft(), rect.bottomLeft())
    gradient.setColorAt(0, color(COLORS.panel_top))
    gradient.setColorAt(.48, color(COLORS.panel_middle))
    gradient.setColorAt(1, color(bottom))
    return gradient


class NavigationButton(QAbstractButton):
    """A real annular section with upright text and an identical pointer region."""

    focus_step = Signal(int)

    def __init__(self, key: str, icon: str, enabled: bool, parent: QWidget):
        super().__init__(parent)
        self.key, self.icon_name = key, icon
        self.compact = False
        self.reveal = 0.0
        self.interactive = False
        self.segment_path = QPainterPath()
        self._focus_path = QPainterPath()
        self._content_center = QPointF()
        self._content_centers = ()
        self.visible_angle = 0.0
        self.setText(TEXT[key])
        self.setAccessibleName(TEXT[key])
        self.setCheckable(True)
        self.setEnabled(enabled)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor if enabled else Qt.CursorShape.ArrowCursor)
        status = TEXT["unavailable" if key == "matching" else "planned"] if not enabled else ""
        self.setToolTip(TEXT[key] + (" · " + status if status else ""))
        self.setAccessibleDescription(status)

    def hitButton(self, point) -> bool:
        return self.interactive and self.segment_path.contains(QPointF(point))

    def set_segment(self, path: QPainterPath, content_center: QPointF, *,
                    content_centers: tuple[QPointF, ...] | None = None) -> None:
        bounds = path.boundingRect().toAlignedRect()
        self.setGeometry(bounds)
        transform = QTransform.fromTranslate(-bounds.x(), -bounds.y())
        local_path = transform.map(path)
        if local_path != self.segment_path:
            self.segment_path = local_path
            inset = QPainterPathStroker()
            inset.setWidth(LAYOUT.focus_width*4)
            self._focus_path = local_path.subtracted(inset.createStroke(local_path))
        self._content_center = content_center-QPointF(bounds.topLeft())
        self._content_centers = tuple(point-QPointF(bounds.topLeft())
                                      for point in content_centers or (content_center,))
        # Rectangular sibling widgets overlap around the arc: the mask also
        # ensures gaps and neighbouring sections receive their own events.
        self.setMask(QRegion(self.segment_path.toFillPolygon().toPolygon()))

    def enterEvent(self, event):
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.update()
        super().leaveEvent(event)

    def keyPressEvent(self, event):
        if not self.interactive:
            event.accept()
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.click()
            event.accept()
        elif event.key() in (Qt.Key.Key_Down, Qt.Key.Key_Right):
            self.focus_step.emit(1)
            event.accept()
        elif event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Left):
            self.focus_step.emit(-1)
            event.accept()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setOpacity(self.reveal)
        painter.setClipPath(self.segment_path)
        selected = self.isChecked() and self.isEnabled()
        hovered = self.underMouse() and self.isEnabled()
        pressed = self.isDown() and self.isEnabled()
        bounds = QRectF(self.rect())
        if selected:
            surface = QLinearGradient(bounds.topLeft(), bounds.bottomRight())
            surface.setColorAt(0, color(COLORS.focus if pressed else COLORS.blue))
            surface.setColorAt(1, color(COLORS.violet))
            painter.setBrush(QBrush(surface))
        else:
            fill = (COLORS.glass_pressed if pressed else COLORS.glass_hover if hovered
                    else COLORS.glass)
            painter.setBrush(color(fill, 235))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawPath(self.segment_path)
        # A glowing accent along the outer edge marks the current and hovered section.
        if selected or hovered:
            accent = QPen(color(COLORS.brand_cyan, 255 if selected else 150), 6 if selected else 4)
            painter.setPen(accent)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(self.segment_path)
        painter.setPen(QPen(color(COLORS.grid_line, 60 if selected else 26), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(self.segment_path)
        ink = COLORS.on_primary if selected else COLORS.on_stage
        for point in self._content_centers:
            cx, cy = point.x(), point.y()
            paint_icon(painter, self.icon_name, QRectF(cx-11, cy-24, 22, 22), ink)
            painter.setFont(font(TYPE.small if self.compact else TYPE.caption, bold=selected))
            painter.setPen(color(ink))
            painter.drawText(QRectF(cx-48, cy+4, 96, 18), Qt.AlignmentFlag.AlignCenter,
                             TEXT.get("nav_" + self.key, self.text()))
            if selected:
                painter.setBrush(color(COLORS.cursor))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawRoundedRect(QRectF(cx-7, cy+25, 14, 3), 1.5, 1.5)
        if self.hasFocus() and self.isEnabled():
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(color(COLORS.on_primary, 170) if selected else color(COLORS.cursor),
                                1 if selected else LAYOUT.icon_stroke))
            painter.drawPath(self._focus_path)


class MenuHub(QAbstractButton):
    """The animated emblem is also the keyboard-accessible menu toggle."""

    def __init__(self, clock: MotionClock, geometry: FingerprintGeometry, parent: QWidget):
        super().__init__(parent)
        self.setFixedSize(76, 96)
        self.setCheckable(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.logo = AnimatedLogo(clock, geometry, self)
        self.logo.move(11, 6)
        self.logo.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def hitButton(self, point) -> bool:
        offset = QPointF(point)-QPointF(38, 38)
        return (offset.x()**2 + offset.y()**2 <= 34**2
                or QRectF(6, 74, 64, 20).contains(QPointF(point)))

    def enterEvent(self, event):
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.update()
        super().leaveEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.click()
            event.accept()
        elif event.key() in (Qt.Key.Key_Down, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Left):
            self.setChecked(True)
            event.accept()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        circle = QRectF(4, 4, 68, 68)
        hovered = self.underMouse() and self.isEnabled()
        paint_emblem_disc(painter, circle, active=self.isChecked() or hovered, pressed=self.isDown())
        painter.setFont(font(TYPE.small, bold=True))
        painter.setPen(color(COLORS.on_stage if self.isChecked() or hovered else COLORS.on_stage_muted))
        painter.drawText(QRectF(0, 76, 76, 18), Qt.AlignmentFlag.AlignCenter, TEXT["menu"])
        if self.hasFocus():
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(color(COLORS.cursor), LAYOUT.focus_width))
            painter.drawEllipse(QRectF(1, 1, 74, 74))


# Sections without a working backend are not shown at all; the ones shown
# share the visible half ring equally.
NAVIGATION_SECTIONS = (("workspace", "command", True), ("restoration", "restore", False),
                       ("quality", "quality", False), ("matching", "matching", False),
                       ("about", "info", True))


class NavigationRail(QWidget):
    """Overlay a white wheel from the left edge without resizing the workspace."""

    page_requested = Signal(str)
    SECTIONS = NAVIGATION_SECTIONS

    def __init__(self, clock: MotionClock, geometry: FingerprintGeometry):
        super().__init__()
        self.clock = clock
        self._compact = False
        self._expanded = False
        self._progress = 0.0
        self._rotation = 0.0
        self._spin_from = 0.0
        self._spin_delta = 0.0
        self._spin_target = 0.0
        self._spin_started = 0.0
        self._spinning = False
        self._spin_duration = LAYOUT.navigation_spin_ms
        self._wheel_remainder = 0.0
        self.setObjectName("NavigationWheel")
        self.buttons = {}
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self.hub = MenuHub(clock, geometry, self)
        self.hub.installEventFilter(self)
        self.logo = self.hub.logo
        self.hub.toggled.connect(self.set_expanded)
        for key, icon, enabled in self.SECTIONS:
            button = NavigationButton(key, icon, enabled, self)
            self.buttons[key] = button
            self._group.addButton(button)
            button.clicked.connect(lambda checked=False, page=key: self._request_page(page))
            button.focus_step.connect(self._move_focus)
        self.hub.raise_()
        self._animation = QVariantAnimation(self)
        self._animation.setDuration(LAYOUT.navigation_transition_ms)
        self._animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._animation.valueChanged.connect(self._apply_progress)
        self._animation.finished.connect(self._finish_transition)
        clock.reduced_changed.connect(self._motion_changed)
        clock.tick.connect(self._tick_rotation)
        self.setAccessibleName(TEXT["menu"])
        self.setAccessibleDescription(TEXT["wheel_scroll_help"])
        self.set_active_page("workspace")
        self._apply_progress(0.0)

    @property
    def is_expanded(self) -> bool:
        return self._expanded

    @property
    def rotation_degrees(self) -> float:
        return self._rotation

    def _expanded_width(self) -> int:
        return (LAYOUT.navigation_compact_expanded_width if self._compact
                else LAYOUT.navigation_width)

    def _center(self) -> QPointF:
        return QPointF(LAYOUT.compact_navigation_width/2, self.height()/2)

    def _radius(self) -> float:
        return min(self._expanded_width()-self._center().x()-DEPTH.shadow_spread-2,
                   self.height()/2-DEPTH.shadow_spread-2)

    def _set_event_filter(self, active: bool) -> None:
        application = QApplication.instance()
        if application is not None:
            if active:
                application.installEventFilter(self)
            else:
                application.removeEventFilter(self)

    def set_section_available(self, key: str, description: str = "") -> None:
        """Unlock a section once a real backend binding exists for it."""
        button = self.buttons[key]
        button.setEnabled(True)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setToolTip(TEXT[key] + (" · " + description if description else ""))
        button.setAccessibleDescription(description)
        # The shares change with the number of sections: start from the home position.
        self._finish_spin()
        self._rotation = self._spin_target = 0.0
        self._position_controls()
        button.update()

    def set_active_page(self, key: str) -> None:
        if key not in self.buttons or not self.buttons[key].isEnabled():
            return
        self.buttons[key].setChecked(True)
        self.hub.setAccessibleDescription(TEXT["current_section"] + " " + TEXT[key])
        self._update_hub_text()

    def _update_hub_text(self) -> None:
        text = TEXT["menu_close" if self._expanded else "menu_open"]
        self.hub.setAccessibleName(text)
        self.hub.setToolTip(text + "\n" + self.hub.accessibleDescription()
                            + "\n" + TEXT["wheel_scroll_help"])

    def set_expanded(self, expanded: bool, *, restore_focus: bool = True) -> None:
        expanded = bool(expanded)
        if self._expanded == expanded:
            return
        if not expanded:
            self._finish_spin()
            self._wheel_remainder = 0.0
        self._expanded = expanded
        blocked = self.hub.blockSignals(True)
        self.hub.setChecked(expanded)
        self.hub.blockSignals(blocked)
        self._position_controls()
        self._update_hub_text()
        self._set_event_filter(expanded and self.isVisible())
        if not expanded and restore_focus and self.isVisible():
            self.hub.setFocus(Qt.FocusReason.OtherFocusReason)
        self._animation.stop()
        target = 1.0 if expanded else 0.0
        if self.clock.reduced or not self.isVisible():
            self._apply_progress(target)
            self._finish_transition()
        else:
            self._animation.setStartValue(self._progress)
            self._animation.setEndValue(target)
            self._animation.start()

    def _apply_progress(self, value: float) -> None:
        self._progress = float(value)
        collapsed = LAYOUT.compact_navigation_width
        self.setFixedWidth(round(collapsed + (self._expanded_width()-collapsed)*self._progress))
        self._position_controls()
        self.update()

    def _position_controls(self) -> None:
        center = self._center()
        outer = max(LAYOUT.navigation_inner_radius+30, self._radius()-LAYOUT.navigation_ring_width)
        radius = (LAYOUT.navigation_inner_radius+outer)/2
        panel = LAYOUT.compact_navigation_width-2*LAYOUT.rail_margin
        self.hub.move(LAYOUT.rail_margin+round((panel-self.hub.width())/2), round(center.y()-38))
        shown = self.shown_buttons()
        span = self.step_degrees
        for button in self.buttons.values():
            if button not in shown:
                button.setVisible(False)
                button.interactive = False
                button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for index, button in enumerate(shown):
            angle = -90 + (index+.5)*span
            gap = LAYOUT.navigation_segment_gap/2
            sections = visible_wheel_sections(center, LAYOUT.navigation_inner_radius, outer,
                                              angle+self._rotation, span/2-gap)
            path = QPainterPath()
            centers = []
            for section, heading in sections:
                path.addPath(section)
                direction = radians(heading)
                centers.append(center + QPointF(radius*cos(direction), radius*sin(direction)))
            button.set_segment(path, centers[0], content_centers=tuple(centers))
            button.visible_angle = min((heading for _, heading in sections), key=abs)
            button.compact = self._compact
            button.reveal = self._progress
            button.interactive = self._expanded and self._progress >= .95 and not self._spinning
            button.setVisible(self._progress > 0)
            focusable = self._expanded and self._progress >= .95
            button.setFocusPolicy(Qt.FocusPolicy.StrongFocus if focusable
                                  else Qt.FocusPolicy.NoFocus)
            button.update()

    def _finish_transition(self) -> None:
        if not self.isVisible():
            return
        if self._expanded and not self._spinning:
            selected = next(button for button in self.buttons.values() if button.isChecked())
            selected.setFocus(Qt.FocusReason.OtherFocusReason)

    def _request_page(self, key: str) -> None:
        if self.buttons[key].isEnabled():
            self.page_requested.emit(key)
            self.set_expanded(False)

    def _move_focus(self, step: int) -> None:
        if self._spinning:
            return
        available = self._available_buttons()
        index = next((i for i, button in enumerate(available) if button.hasFocus()), None)
        target = (0 if step > 0 else -1) if index is None else (index+step) % len(available)
        available[target].setFocus(Qt.FocusReason.OtherFocusReason)

    def shown_buttons(self) -> list[NavigationButton]:
        """Only sections with a working backend appear on the wheel, in menu order."""
        return [button for button in self.buttons.values() if button.isEnabled()]

    @property
    def step_degrees(self) -> float:
        """One scroll step moves the ring by exactly one section."""
        return 180/max(1, len(self.shown_buttons()))

    def _available_buttons(self) -> list[NavigationButton]:
        return sorted((button for button in self.buttons.values() if button.isEnabled()),
                      key=lambda button: button.visible_angle)

    def rotate_steps(self, steps: int) -> None:
        """Advance the ring without selecting or requesting a page."""
        if not steps:
            return
        if not self._expanded:
            self.set_expanded(True)
        self._spin_by(steps, LAYOUT.navigation_spin_ms)

    def _spin_by(self, steps: int, duration: int) -> None:
        now = self.clock.milliseconds
        self._advance_rotation(now)
        previous_target = self._spin_target if self._spinning else self._rotation
        remaining = (self._spin_delta*(1-self._spin_easing(now))) if self._spinning else 0.0
        delta = remaining + steps*self.step_degrees
        if abs(delta) > 360:
            direction = -1 if delta < 0 else 1
            delta = direction*(abs(delta) % 360 or 360)
        self._spin_from = self._rotation
        self._spin_delta = delta
        self._spin_target = (previous_target+steps*self.step_degrees) % 360
        self._spin_started = now
        self._spin_duration = duration
        self._spinning = True
        for button in self.buttons.values():
            button.setDown(False)
        if self.clock.reduced or not self.isVisible():
            self._finish_spin()
        else:
            self._position_controls()
            self.update()

    def _spin_easing(self, milliseconds: float) -> float:
        elapsed = max(0.0, min(1.0, (milliseconds-self._spin_started)/self._spin_duration))
        return 1-(1-elapsed)**3

    def _advance_rotation(self, milliseconds: float) -> None:
        if not self._spinning:
            return
        amount = self._spin_easing(milliseconds)
        self._rotation = (self._spin_from+self._spin_delta*amount) % 360
        if amount >= 1:
            self._rotation = self._spin_target
            self._spinning = False
        self._position_controls()
        self.update()

    def _finish_spin(self) -> None:
        if self._spinning:
            self._rotation = self._spin_target
            self._spinning = False
            self._position_controls()
            self.update()

    def _tick_rotation(self, milliseconds: float) -> None:
        if self.isVisible():
            self._advance_rotation(milliseconds)

    def wheelEvent(self, event):
        if event.phase() == Qt.ScrollPhase.ScrollBegin:
            self._wheel_remainder = 0.0
        pixels = event.pixelDelta()
        angle = event.angleDelta()
        delta = (pixels.y() or pixels.x())/40 if not pixels.isNull() else (angle.y() or angle.x())/120
        self._wheel_remainder += delta
        steps = trunc(self._wheel_remainder)
        if steps:
            self._wheel_remainder -= steps
            self.rotate_steps(-steps)
        if event.phase() == Qt.ScrollPhase.ScrollEnd:
            self._wheel_remainder = 0.0
        event.accept()

    def _motion_changed(self, reduced: bool) -> None:
        if reduced:
            self._finish_spin()
            self._animation.stop()
            self._apply_progress(1.0 if self._expanded else 0.0)
            self._finish_transition()

    def _close_after_focus_change(self) -> None:
        focused = QApplication.focusWidget()
        if self._expanded and focused is not self and not self.isAncestorOf(focused):
            self.set_expanded(False, restore_focus=False)

    def set_compact(self, compact: bool) -> None:
        if self._compact != compact:
            self._compact = compact
            self._animation.stop()
            self._apply_progress(1.0 if self._expanded else 0.0)
            self._finish_transition()

    def eventFilter(self, watched, event) -> bool:
        if (event.type() == QEvent.Type.Wheel and isinstance(watched, QWidget)
                and (watched is self or self.isAncestorOf(watched))):
            self.wheelEvent(event)
            return True
        if self._expanded and watched is self.window() and event.type() == QEvent.Type.WindowDeactivate:
            self.set_expanded(False, restore_focus=False)
            return False
        if not self._expanded or event.type() not in (
                QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress,
                QEvent.Type.MouseButtonPress, QEvent.Type.FocusIn):
            return False
        if not isinstance(watched, QWidget) or watched.window() is not self.window():
            return False
        if event.type() == QEvent.Type.ShortcutOverride:
            if event.key() == Qt.Key.Key_Escape:
                # Claim Escape before MainWindow's focus-view QShortcut.
                event.accept()
                return True
        elif event.type() == QEvent.Type.KeyPress:
            if event.key() == Qt.Key.Key_Escape:
                self.set_expanded(False)
                return True
            if watched is self.hub or self.isAncestorOf(watched):
                if (self._progress < .95 or self._spinning) and event.key() in (
                        Qt.Key.Key_Tab, Qt.Key.Key_Backtab, Qt.Key.Key_Down,
                        Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Left):
                    event.accept()
                    return True
                if event.key() in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab):
                    available = [self.hub] + self._available_buttons()
                    current = QApplication.focusWidget()
                    index = available.index(current) if current in available else 0
                    backwards = (event.key() == Qt.Key.Key_Backtab
                                 or bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier))
                    available[(index+(-1 if backwards else 1)) % len(available)].setFocus(
                        Qt.FocusReason.BacktabFocusReason if backwards else Qt.FocusReason.TabFocusReason)
                    return True
                if watched is self.hub and event.key() in (
                        Qt.Key.Key_Down, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Left):
                    self._move_focus(-1 if event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Left) else 1)
                    return True
        elif watched is not self and not self.isAncestorOf(watched):
            if event.type() == QEvent.Type.FocusIn:
                # Mouse focus is assigned before its press reaches the filter.
                # Defer focus-only dismissal so the press can restore the hub.
                QTimer.singleShot(0, self, self._close_after_focus_change)
            else:
                self.set_expanded(False)
                return True
        return False

    def mousePressEvent(self, event):
        if self._expanded:
            if self._spinning:
                event.accept()
                return
            for button in self.buttons.values():
                if button.isVisible() and button.hitButton(button.mapFrom(self, event.position().toPoint())):
                    event.accept()
                    return
            self.set_expanded(False)
            event.accept()
        else:
            super().mousePressEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "hub"):
            self._position_controls()

    def showEvent(self, event):
        super().showEvent(event)
        self._set_event_filter(self._expanded)

    def hideEvent(self, event):
        self._set_event_filter(False)
        self._animation.stop()
        self._apply_progress(1.0 if self._expanded else 0.0)
        super().hideEvent(event)

    def _paint_rail(self, painter: QPainter) -> None:
        """Deep navy to brand blue, with soft cyan/violet light waves near the base."""
        margin = LAYOUT.rail_margin
        width, height = LAYOUT.compact_navigation_width, self.height()
        rail = QRectF(margin, margin, width-2*margin, height-2*margin)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        for spread in range(DEPTH.shadow_spread, 0, -1):
            painter.setBrush(color(COLORS.note_shadow, 6))
            painter.drawRoundedRect(rail.adjusted(-spread, -spread+2, spread, spread+2),
                                    LAYOUT.rail_radius+spread, LAYOUT.rail_radius+spread)
        gradient = QLinearGradient(rail.topLeft(), rail.bottomLeft())
        gradient.setColorAt(0, color(COLORS.stage_deep))
        gradient.setColorAt(.55, color(COLORS.stage))
        gradient.setColorAt(1, color(COLORS.rail_bottom))
        painter.setBrush(QBrush(gradient))
        painter.drawRoundedRect(rail, LAYOUT.rail_radius, LAYOUT.rail_radius)
        painter.save()
        clip = QPainterPath()
        clip.addRoundedRect(rail, LAYOUT.rail_radius, LAYOUT.rail_radius)
        painter.setClipPath(clip)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for index, (ink, alpha) in enumerate(((COLORS.accent, 150), (COLORS.blue, 120),
                                              (COLORS.violet, 130), (COLORS.accent, 70))):
            y = rail.bottom() - 120 + index*13
            wave = QPainterPath()
            wave.moveTo(rail.left()-6, y)
            wave.cubicTo(rail.left()+width*.35, y-46+index*9,
                         rail.left()+width*.65, y+38-index*6, rail.right()+6, y-20)
            painter.setPen(QPen(color(ink, alpha//3), 5))
            painter.drawPath(wave)
            painter.setPen(QPen(color(ink, alpha), 1.2))
            painter.drawPath(wave)
        painter.restore()
        painter.setBrush(Qt.BrushStyle.NoBrush)
        edge = QLinearGradient(rail.topLeft(), rail.bottomLeft())
        edge.setColorAt(0, color(COLORS.brand_cyan, 110))
        edge.setColorAt(1, color(COLORS.violet, 110))
        painter.setPen(QPen(QBrush(edge), 1))
        painter.drawRoundedRect(rail.adjusted(.5, .5, -.5, -.5),
                                LAYOUT.rail_radius, LAYOUT.rail_radius)

    def paintEvent(self, event):
        painter = QPainter(self)
        self._paint_rail(painter)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self._progress > 0:
            center = self._center()
            radius = self._radius()
            painter.setOpacity(self._progress)
            shell = annular_sector(center, 0, radius, -90, 90)
            # A soft cyan glow instead of a grey drop shadow, as light on the dark board.
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for spread in range(DEPTH.shadow_spread, 0, -1):
                painter.setPen(QPen(color(COLORS.brand_cyan, 5), spread*2.4))
                painter.drawPath(shell)
            body = QLinearGradient(shell.boundingRect().topLeft(), shell.boundingRect().bottomRight())
            body.setColorAt(0, color(COLORS.stage_deep, 245))
            body.setColorAt(1, color(COLORS.stage, 245))
            painter.setBrush(QBrush(body))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawPath(shell)
            edge = QLinearGradient(shell.boundingRect().topLeft(), shell.boundingRect().bottomLeft())
            edge.setColorAt(0, color(COLORS.brand_cyan))
            edge.setColorAt(1, color(COLORS.violet))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QBrush(edge), 1.5))
            painter.drawPath(shell)
            # A thin track just inside the rim, like a dial bezel.
            inset = 6
            arc = QRectF(center.x()-radius+inset, center.y()-radius+inset,
                         2*(radius-inset), 2*(radius-inset))
            painter.setPen(QPen(color(COLORS.grid_line, 22), 1, Qt.PenStyle.DashLine))
            painter.drawArc(arc, -90*16, 180*16)
            inner = LAYOUT.navigation_inner_radius-5
            disc = QRectF(center.x()-inner, center.y()-inner, inner*2, inner*2)
            hub = QLinearGradient(disc.topLeft(), disc.bottomRight())
            hub.setColorAt(0, color(COLORS.stage))
            hub.setColorAt(1, color(COLORS.stage_deep))
            painter.setBrush(QBrush(hub))
            painter.setPen(QPen(QBrush(edge), 1.2))
            painter.drawEllipse(disc)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(color(COLORS.grid_line, 30), 1))
            painter.drawEllipse(center, 58, 58)
