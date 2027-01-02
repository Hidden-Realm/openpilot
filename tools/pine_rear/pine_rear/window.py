"""The window: what the camera sees, what is known of it, how every part does, and the few things that can be set."""

from __future__ import annotations

from dataclasses import replace
import math
import sys
import threading

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QFrame,
                               QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox, QPushButton, QSizePolicy, QSystemTrayIcon,
                               QVBoxLayout, QWidget)

from openpilot.starpilot.pine.sense.paint import YELLOW
from openpilot.starpilot.pine.sense.tracks import SIZES
from pine_rear import VERSION, startup, words
from pine_rear.camera import cameras, likely
from pine_rear.engine import Engine, View
from pine_rear.lens import Check, Lens, board_picture

REFRESH = 66  # ms
SHOWN = 960, 540
COLORS = {words.GOOD: "#4ade80", words.WAITING: "#fbbf24", words.BAD: "#f87171"}
LANE, PAINT_WHITE, PAINT_YELLOW = 3.6, QColor("#e5e7eb"), QColor("#facc15")
STYLE = """
* { font-family: "Segoe UI", "Inter", sans-serif; font-size: 14px; color: #e5e7eb; }
QMainWindow, QDialog, QMenu { background: #0b0f14; }
QFrame#card { background: #131a22; border-radius: 12px; }
QLabel { background: transparent; }
QLabel#title { color: #8b98a8; font-size: 12px; }
QLabel#word { font-size: 16px; font-weight: 600; }
QLabel#more { color: #8b98a8; font-size: 12px; }
QLabel#trouble { color: #fbbf24; font-size: 12px; }
QPushButton { background: #1d2733; border: 0; border-radius: 9px; padding: 9px 16px; }
QPushButton:hover { background: #273444; }
QPushButton:checked { background: #b91c1c; }
QComboBox, QLineEdit, QDoubleSpinBox { background: #1d2733; border: 1px solid #2b394a; border-radius: 7px; padding: 6px 8px; min-width: 220px; }
QComboBox QAbstractItemView { background: #1d2733; selection-background-color: #2f4157; }
QMenu::item:selected { background: #273444; }
"""


def icon() -> QIcon:
  picture = QPixmap(64, 64)
  picture.fill(Qt.GlobalColor.transparent)
  with QPainter(picture) as painter:
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#14532d"))
    painter.drawRoundedRect(2, 2, 60, 60, 14, 14)
    painter.setBrush(QColor("#4ade80"))
    painter.drawPolygon(QPolygonF([QPointF(14, 50), QPointF(28, 14), QPointF(36, 14), QPointF(50, 50)]))
    painter.setBrush(QColor("#14532d"))
    for top, tall, wide in ((19, 6, 2), (30, 7, 3), (42, 8, 4)):
      painter.drawRect(QRectF(32 - wide / 2, top, wide, tall))
  return QIcon(picture)


def colored(view: View, size: tuple[int, int] = SHOWN) -> np.ndarray:
  y = cv2.resize(view.y, size, interpolation=cv2.INTER_AREA)
  uv = cv2.resize(view.uv, (size[0] // 2, size[1] // 2), interpolation=cv2.INTER_AREA)
  return cv2.cvtColorTwoPlane(y, uv, cv2.COLOR_YUV2RGB_NV12)


class Picture(QWidget):
  """The camera's picture with what was found in it."""

  def __init__(self):
    super().__init__()
    self.view = View()
    self.hint = ""
    self.setMinimumSize(560, 315)
    self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

  def sizeHint(self) -> QSize:
    return QSize(*SHOWN)

  def paintEvent(self, _event) -> None:
    view = self.view
    with QPainter(self) as painter:
      painter.setRenderHint(QPainter.RenderHint.Antialiasing)
      painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
      whole = QPainterPath()
      whole.addRoundedRect(QRectF(self.rect()), 12, 12)
      painter.setClipPath(whole)
      painter.fillRect(self.rect(), QColor("#05080b"))
      if view.y is None:
        painter.setPen(QColor("#8b98a8"))
        painter.drawText(self.rect().adjusted(30, 30, -30, -30), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.hint)
        return
      picture = colored(view)
      tall, wide = view.y.shape
      scale = min(self.width() / wide, self.height() / tall)
      painter.translate((self.width() - wide * scale) / 2, (self.height() - tall * scale) / 2)
      painter.scale(scale, scale)
      painter.drawImage(QRectF(0, 0, wide, tall), QImage(picture.data, picture.shape[1], picture.shape[0], picture.strides[0], QImage.Format.Format_RGB888))
      for points, style in view.lines:
        if len(points) > 1:
          color = QColor(PAINT_YELLOW if style is not None and style & YELLOW else PAINT_WHITE)
          color.setAlpha(210 if style is not None else 90)
          painter.setPen(QPen(color, 5))
          painter.drawPolyline(QPolygonF([QPointF(u, v) for u, v in points.tolist()]))
      painter.setFont(QFont("Segoe UI", 20))
      known = {car[0]: car for car in view.cars}
      for left, top, right, bottom, number in view.boxes:
        car = known.get(number)
        painter.setPen(QPen(QColor("#4ade80" if car is not None else "#64748b"), 4))
        painter.drawRoundedRect(QRectF(left, top, right - left, bottom - top), 8, 8)
        if car is not None:
          painter.drawText(QPointF(min(left, wide - 150) + 4, top - 10), f"{math.hypot(car[2] + view.back, car[3]) * 3.281:.0f} ft")


class FromAbove(QWidget):
  """The same from above, as the comma is told it: we at the top, the road behind us below."""

  def __init__(self):
    super().__init__()
    self.view = View()
    self.setMinimumSize(200, 260)
    self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

  def paintEvent(self, _event) -> None:
    view = self.view
    with QPainter(self) as painter:
      painter.setRenderHint(QPainter.RenderHint.Antialiasing)
      whole = QPainterPath()
      whole.addRoundedRect(QRectF(self.rect()), 12, 12)
      painter.setClipPath(whole)
      painter.fillRect(self.rect(), QColor("#131a22"))
      meter = self.height() / 72
      painter.translate(self.width() / 2, 8 * meter)

      def at(x: float, y: float) -> QPointF:
        return QPointF(-y * meter * 1.6, -x * meter)  # wider than it is, to tell lanes apart

      for side, held in ((1, view.hold[0]), (-1, view.hold[1])):
        if held:
          painter.fillRect(QRectF(at(4, side * LANE * 1.5 if side > 0 else -LANE * 0.5), at(-26, side * LANE * 0.5 if side > 0 else -LANE * 1.5)),
                           QColor(248, 113, 113, 60))
      for offset in (-1.5, -0.5, 0.5, 1.5):
        painter.setPen(QPen(QColor("#334155"), 2, Qt.PenStyle.SolidLine if abs(offset) > 1 else Qt.PenStyle.DashLine))
        painter.drawLine(at(8, offset * LANE), at(-64, offset * LANE))
      self._car(painter, at, meter, 0.0, 0.0, 0.0, "car", QColor("#38bdf8"), "")
      for _, kind, x, y, yaw, vx, _, moving, _ in view.cars:
        faster = vx - view.speed
        said = f"{faster * 2.237:+.0f}" if moving and abs(faster) > 0.5 and math.cos(yaw) > 0 else ""
        self._car(painter, at, meter, x, y, yaw, kind, QColor("#4ade80" if moving else "#64748b"), said)

  @staticmethod
  def _car(painter, at, meter, x, y, yaw, kind, color, said) -> None:
    long, wide = SIZES.get(kind, (4.7, 1.8))[:2]
    painter.save()
    painter.translate(at(x, y))
    painter.rotate(-math.degrees(yaw))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(color)
    painter.drawRoundedRect(QRectF(-wide * meter * 0.8, -long * meter / 2, wide * meter * 1.6, long * meter), 3, 3)
    painter.restore()
    if said:
      painter.setPen(QColor("#e5e7eb"))
      painter.drawText(at(x, y) + QPointF(wide * meter * 0.8 + 5, 5), said)


class Card(QFrame):
  def __init__(self, title: str):
    super().__init__(objectName="card")
    layout = QVBoxLayout(self)
    layout.setContentsMargins(14, 10, 14, 10)
    layout.setSpacing(2)
    self.word, self.more = QLabel(objectName="word"), QLabel(objectName="more")
    self.more.setWordWrap(True)
    for label in (QLabel(title, objectName="title"), self.word, self.more):
      layout.addWidget(label)

  def say(self, how: str, word: str, more: str) -> None:
    self.word.setText(f'<span style="color:{COLORS[how]}">●</span>&nbsp; {word}')
    self.more.setText(more)
    self.more.setVisible(bool(more))


class LensCheck(QDialog):
  """The chessboard on this screen, and the camera held before it. The pictures are looked at on a thread of their own."""
  seen = Signal()

  def __init__(self, engine: Engine, parent=None):
    super().__init__(parent)
    self.engine, self.check, self.lens = engine, Check(), None
    self.trouble = ""
    self.setWindowTitle("Lens check")
    self.setStyleSheet("background: white; color: #111827;")
    self._board: QPixmap | None = None
    self._over = threading.Event()
    self.seen.connect(self._seen)
    self._thread = threading.Thread(target=self._look, daemon=True, name="lens check")
    self._thread.start()

  def _look(self) -> None:
    last = None
    while not self._over.is_set():
      raw = self.engine.raw
      if raw is None or raw is last:
        self._over.wait(0.02)
        continue
      last = raw
      try:
        new = self.check.look(raw)
        if new and self.check.part >= 1 and self.check.reaches > 0.75:
          self.lens = self.check.measure()
          self._over.set()
      except ValueError as error:
        self.trouble, self.check = f"{error}. Once more, please.", Check()
      self.seen.emit()

  def _seen(self) -> None:
    self.update()
    if self.lens is not None:
      self.accept()

  def done(self, result: int) -> None:
    self._over.set()
    self._thread.join(3.0)
    super().done(result)

  def resizeEvent(self, event) -> None:
    super().resizeEvent(event)
    self._board = None

  def paintEvent(self, _event) -> None:
    wide, tall = self.width(), self.height()
    foot = 92
    with QPainter(self) as painter:
      painter.fillRect(self.rect(), Qt.GlobalColor.white)
      if self._board is None:
        ratio = self.devicePixelRatioF()
        board = board_picture(round(wide * ratio), round((tall - foot) * ratio))
        self._board = QPixmap.fromImage(QImage(board.tobytes(), board.shape[1], board.shape[0], board.shape[1], QImage.Format.Format_Grayscale8))
        self._board.setDevicePixelRatio(ratio)
      painter.drawPixmap(0, 0, self._board)
      found = self.check.seen is not None
      painter.setPen(QColor("#111827"))
      painter.setFont(QFont("Segoe UI", 12))
      where = QRectF(24, tall - foot, wide - 48, 50)
      if self.trouble:
        say = self.trouble
      elif self.check.part >= 1:
        say = "Nearly done: now hold the camera so that the board is near the edge of its picture."
      elif found:
        say = "Good. Now from another place: from the sides, from above, nearer, tilted. Let the board come near every edge of the picture."
      else:
        say = "Hold the camera in front of this screen so that it sees the whole board, 8 to 20 inches away, and keep it still for a moment. Esc ends this."
      painter.drawText(where, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, say)
      painter.setPen(Qt.PenStyle.NoPen)
      painter.setBrush(QColor("#e5e7eb"))
      painter.drawRoundedRect(QRectF(24, tall - 30, wide - 48, 10), 5, 5)
      painter.setBrush(QColor("#16a34a" if found else "#9ca3af"))
      painter.drawRoundedRect(QRectF(24, tall - 30, (wide - 48) * max(self.check.part, 0.01), 10), 5, 5)


class Settings(QDialog):
  def __init__(self, engine: Engine, parent=None):
    super().__init__(parent)
    self.engine, saved = engine, engine.saved
    self.setWindowTitle("Settings")
    form = QFormLayout()
    form.setVerticalSpacing(10)
    self.camera = QComboBox()
    self._cameras = cameras()
    for one in self._cameras:
      self.camera.addItem(one.name)
    if (now := likely(self._cameras, saved.camera)) is not None:
      self.camera.setCurrentIndex(self._cameras.index(now))
    self.upside_down, self.mirrored = QCheckBox("It is mounted upside down"), QCheckBox("Its picture is mirrored")
    self.upside_down.setChecked(saved.upside_down)
    self.mirrored.setChecked(saved.mirrored)
    self.back, self.left = self._inches(saved.mount.back, 20, 400), self._inches(saved.mount.left, -60, 60)
    self.up = self._inches(saved.mount.up, 10, 150)
    self.measured = QCheckBox("I measured it (otherwise it is found while driving)")
    self.measured.setChecked(saved.height_known)
    self.up.setEnabled(saved.height_known)
    self.measured.toggled.connect(self.up.setEnabled)
    self.code, self.address = QLineEdit(saved.code), QLineEdit(saved.address)
    self.code.setPlaceholderText("only without the cable")
    self.address.setPlaceholderText("found by itself")
    self.start = QCheckBox("Start with Windows, in the tray")
    self.start.setChecked(startup.on())
    self.start.setEnabled(startup.possible())
    for name, field in (("Camera", self.camera), ("", self.upside_down), ("", self.mirrored), ("Behind the comma", self.back),
                        ("Left of the car's middle", self.left), ("Above the road", self.up), ("", self.measured), ("Wi-Fi code", self.code),
                        ("Comma's Wi-Fi address", self.address), ("", self.start)):
      form.addRow(name, field)
    told = QLabel("Measure from the comma's lenses on the windshield straight back to the camera's lens. A few inches do not matter.", objectName="more")
    told.setWordWrap(True)
    anew = QPushButton("Forget how the camera points")
    anew.clicked.connect(self._anew)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(self.accept)
    buttons.rejected.connect(self.reject)
    layout = QVBoxLayout(self)
    layout.setContentsMargins(22, 20, 22, 18)
    layout.setSpacing(14)
    layout.addLayout(form)
    for widget in (told, anew, buttons):
      layout.addWidget(widget)

  @staticmethod
  def _inches(meters: float, least: float, most: float) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(least, most)
    box.setDecimals(1)
    box.setSuffix(" in")
    box.setValue(meters / 0.0254)
    return box

  def _anew(self) -> None:
    def forget(saved) -> None:
      saved.mount, saved.aimed = saved.mount.turned(0.0, 0.0, 0.0), False
    self.engine.change(forget)
    self.sender().setText("Forgotten. It is found again on the next drive.")

  def accept(self) -> None:
    saved = self.engine.saved
    moved = [(box.value() * 0.0254, old) for box, old in ((self.back, saved.mount.back), (self.left, saved.mount.left), (self.up, saved.mount.up))]
    back, left, up = (new if abs(new - old) > 0.003 else old for new, old in moved)
    known = self.measured.isChecked()

    def put(saved) -> None:
      saved.turn_over(self.upside_down.isChecked(), self.mirrored.isChecked())
      saved.mount, saved.height_known = replace(saved.mount, back=back, left=left, up=up if known else saved.mount.up), known
    turned = (self.upside_down.isChecked(), self.mirrored.isChecked()) != (saved.upside_down, saved.mirrored)
    if turned or known != saved.height_known or (back, left) != (saved.mount.back, saved.mount.left) or known and up != saved.mount.up:
      self.engine.change(put)
    if self._cameras and (chosen := self._cameras[self.camera.currentIndex()].name) != (self.engine.status.camera_name or saved.camera):
      saved.camera = chosen
      self.engine.camera_changed()
    saved.code, saved.address = self.code.text().strip(), self.address.text().strip()
    self.engine.code_changed()
    if startup.possible() and self.start.isChecked() != startup.on():
      startup.put(self.start.isChecked())
    saved.write()
    super().accept()


class Window(QMainWindow):
  def __init__(self, engine: Engine, *, tray: bool = True):
    super().__init__()
    self.engine, self._leaving, self._awake = engine, False, False
    self.setWindowTitle(f"PINE Rear Camera {VERSION}")
    self.setWindowIcon(icon())
    self.picture, self.above = Picture(), FromAbove()
    titles = {"comma": "Comma", "camera": "Camera", "detector": "Car detector", "aim": "Where the camera points"}
    self.cards = {name: Card(title) for name, title in titles.items()}
    self.trouble = QLabel(objectName="trouble")
    self.trouble.setWordWrap(True)
    self.record = QPushButton("Record")
    self.record.setCheckable(True)
    self.record.setToolTip("Keeps the pictures in this computer's Videos folder. Nothing is sent anywhere.")
    self.record.toggled.connect(self._record)
    buttons = QHBoxLayout()
    buttons.addWidget(self.record)
    for name, does in (("Check the lens", self.check_lens), ("Settings", self.settings)):
      button = QPushButton(name)
      button.clicked.connect(does)
      buttons.addWidget(button)
    buttons.addStretch(1)
    side = QVBoxLayout()
    side.setSpacing(10)
    for card in self.cards.values():
      side.addWidget(card)
    side.addWidget(self.above, 1)
    left = QVBoxLayout()
    left.setSpacing(12)
    left.addWidget(self.picture, 1)
    left.addWidget(self.trouble)
    left.addLayout(buttons)
    whole = QWidget()
    grid = QGridLayout(whole)
    grid.setContentsMargins(16, 16, 16, 16)
    grid.setHorizontalSpacing(16)
    grid.addLayout(left, 0, 0)
    grid.addLayout(side, 0, 1)
    grid.setColumnStretch(0, 1)
    grid.setColumnMinimumWidth(1, 300)
    self.setCentralWidget(whole)
    room = self.screen().availableGeometry()
    self.resize(min(1290, room.width() - 40), min(760, room.height() - 60))
    self.tray = self._tray() if tray and QSystemTrayIcon.isSystemTrayAvailable() else None
    self._timer = QTimer(self)
    self._timer.timeout.connect(self.refresh)
    self._timer.start(REFRESH)
    self.refresh()

  def _tray(self) -> QSystemTrayIcon:
    tray = QSystemTrayIcon(icon(), self)
    menu = QMenu(self)
    for name, does in (("Open", self.come), ("Quit", self.leave)):
      action = QAction(name, menu)
      action.triggered.connect(does)
      menu.addAction(action)
    tray.setContextMenu(menu)
    tray.activated.connect(lambda why: self.come() if why == QSystemTrayIcon.ActivationReason.Trigger else None)
    tray.show()
    return tray

  def come(self) -> None:
    self.showNormal()
    self.raise_()
    self.activateWindow()

  def leave(self) -> None:
    self._leaving = True
    self.close()
    QApplication.quit()

  def closeEvent(self, event) -> None:
    if self.tray is not None and not self._leaving:
      self.hide()
      self.tray.showMessage("PINE Rear Camera", "It goes on working here. Right-click to quit.", icon(), 4000)
      event.ignore()
      return
    super().closeEvent(event)
    QApplication.quit()

  def refresh(self) -> None:
    status, view, saved = self.engine.status, self.engine.view, self.engine.saved
    connected = status.link.what == "connected"
    if connected != self._awake:
      self._awake = connected
      startup.stay_awake(connected)
    if self.tray is not None:
      self.tray.setToolTip("PINE Rear Camera: " + words.comma(status.link)[1])
    if not self.isVisible() or self.isMinimized():
      return
    self.cards["comma"].say(*words.comma(status.link))
    self.cards["camera"].say(*words.camera(status, view.rate))
    self.cards["detector"].say(*words.detector(status))
    self.cards["aim"].say(*words.aim(status, saved.aimed, view.speed > 3, True, connected))
    said = status.trouble
    if status.recording:
      said = f"Recording {status.recording}: {status.recorded} pictures" + (f". {said}" if said else "")
    elif not saved.lens.checked and not said:
      said = "The lens was not checked yet: distances are a little rough. It takes two minutes, before the camera is mounted."
    self.trouble.setText(said)
    self.picture.hint = words.camera(status, 0)[2] if status.camera != "running" else "The first picture comes."
    self.picture.view = self.above.view = view
    self.picture.update()
    self.above.update()

  def _record(self, on: bool) -> None:
    self.record.setText("Stop recording" if on else "Record")
    try:
      self.engine.record(on)
    except OSError as error:
      self.record.setChecked(False)
      QMessageBox.warning(self, "Record", f"Nothing can be written there: {error}")

  def check_lens(self) -> None:
    if self.engine.raw is None:
      QMessageBox.information(self, "Check the lens", "Plug in the camera first.")
      return
    check = LensCheck(self.engine, self)
    check.showFullScreen()
    if check.exec() and check.lens is not None:
      self.take_lens(check.lens)
      QMessageBox.information(self, "Check the lens", f"Done. The corners are {check.lens.error:.2f} points off on average.")

  def take_lens(self, lens: Lens) -> None:
    def put(saved) -> None:
      saved.lens, saved.mount, saved.aimed = lens, saved.mount.turned(0.0, 0.0, 0.0), False
    self.engine.change(put)

  def settings(self) -> None:
    Settings(self.engine, self).exec()


def run(engine: Engine, *, in_tray: bool = False) -> int:
  app = QApplication.instance() or QApplication(sys.argv[:1])
  app.setStyleSheet(STYLE)
  app.setApplicationName("PINE Rear Camera")
  app.setQuitOnLastWindowClosed(False)
  window = Window(engine)
  if not in_tray or window.tray is None:
    window.show()
  engine.start()
  try:
    return app.exec()
  finally:
    engine.close()
