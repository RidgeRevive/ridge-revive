"""One bounded, elapsed-time animation clock per window; no scientific state."""
from dataclasses import dataclass
from math import cos
from PySide6.QtCore import QObject, QElapsedTimer, QTimer, Qt, Signal


LOGO_CYCLE_MS = 6000.0
LOGO_HOLD_START = .52
LOGO_HOLD_END = .74


def smooth(value: float) -> float:
    value = max(0.0, min(1.0, value))
    return value * value * (3.0 - 2.0 * value)


@dataclass(frozen=True)
class MotionFrame:
    draw: float
    fade: float
    tint: float


def logo_frame(milliseconds: float) -> MotionFrame:
    """The draw/fade envelope gives the complete emblem a 1.32-second hold."""
    phase = (milliseconds % LOGO_CYCLE_MS) / LOGO_CYCLE_MS
    return MotionFrame(smooth(phase/LOGO_HOLD_START),
                       smooth((phase-LOGO_HOLD_END)/(1-LOGO_HOLD_END)),
                       (1-cos(phase*6.283185307))/2)


def logo_completion(milliseconds: float) -> float:
    """Blend fragments into full ridges before the complete-emblem hold."""
    frame = logo_frame(milliseconds)
    return smooth((frame.draw*(1-frame.fade)-.72)/.28)


def ridge_opacity(milliseconds: float, ridge: int, segment: int, complete: float) -> float:
    """Asymmetric fragment pulses repeat with fixed, irregular phase offsets."""
    seed = (ridge+1)*137 + (segment+1)*83
    speed = 2 if seed % 3 == 0 else 1
    phase = (((milliseconds % LOGO_CYCLE_MS)/LOGO_CYCLE_MS)*speed + (seed % 997)/997) % 1
    attack = .07 + (seed % 5)*.014
    hold = .14 + (seed % 7)*.024
    release = .13 + (seed % 4)*.025
    visible = smooth(phase/attack) * (1-smooth((phase-attack-hold)/release))
    complete = max(0.0, min(1.0, complete))
    return complete + (1-complete)*visible


def background_frame(milliseconds: float) -> MotionFrame:
    phase = (milliseconds % 7200) / 7200
    opacity = smooth(phase / .18) * (1 - smooth((phase - .72) / .28))
    return MotionFrame(smooth(phase / .58), opacity, phase)


class MotionClock(QObject):
    """Pause without phase jumps; child timer is released with its Qt owner."""

    tick = Signal(float)
    reduced_changed = Signal(bool)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self.reduced = False
        self.active = False
        self._accumulated = 0.0
        self._elapsed = QElapsedTimer()
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self._emit_frame)

    @property
    def milliseconds(self) -> float:
        return self._accumulated + (self._elapsed.elapsed() if self.timer.isActive() else 0)

    def _sync(self) -> None:
        should_run = self.active and not self.reduced
        if should_run and not self.timer.isActive():
            self._elapsed.start()
            self.timer.start()
        elif not should_run and self.timer.isActive():
            self._accumulated += self._elapsed.elapsed()
            self.timer.stop()
        self.tick.emit(self.milliseconds)

    def set_active(self, active: bool) -> None:
        self.active = bool(active)
        self._sync()

    def set_reduced(self, reduced: bool) -> None:
        if self.reduced == bool(reduced):
            return
        self.reduced = bool(reduced)
        self._sync()
        self.reduced_changed.emit(self.reduced)

    def _emit_frame(self) -> None:
        self.tick.emit(self.milliseconds)
