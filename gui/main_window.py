"""Accessible main window for DICOM Explorer (pure local spatial Focus Lens description)."""
from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from core.audio_engine import LocalSpeaker
from core.dicom_loader import DicomLoadError, StudyData, load_study
from core.region_analyzer import (
    GRID_LEVELS,
    RegionInfo,
    analyze_focus,
    compare_region_across_series,
    describe_whole_slice,
    find_largest_asymmetry,
    grid_level_label,
    lens_steps,
    opposite_breast_mean_for,
    quick_context_text,
    study_summary_text,
)
from desktop.i18n import is_arabic, language, tr
from gui.region_grid import RegionMapView
from gui.workers import run_task


def _label(text: str, role: str | None = None) -> QLabel:
    lbl = QLabel(text)
    lbl.setWordWrap(True)
    if role:
        lbl.setObjectName(role)
    return lbl


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DICOM Explorer")
        self.resize(1020, 820)
        self.setAcceptDrops(True)
        self.setLayoutDirection(Qt.LayoutDirection.RightToLeft if is_arabic() else Qt.LayoutDirection.LeftToRight)

        self.study: StudyData | None = None
        self.slice_idx = 0
        self.grid_level_idx = 0
        self.region_row = lens_steps(GRID_LEVELS[0]) // 2
        self.region_col = lens_steps(GRID_LEVELS[0]) // 2
        self.current_region: RegionInfo | None = None
        self.current_whole_slice: str = ""
        self.whole_slice_mode = False
        self.bookmarks: set[int] = set()
        self._task = None
        self.speaker = LocalSpeaker(
            lang=language(),
            rate=165,
            on_error=lambda _e: None,
        )

        self._build_ui()
        self._setup_shortcuts()

    @property
    def grid_size(self) -> int:
        return GRID_LEVELS[self.grid_level_idx]

    @property
    def steps(self) -> int:
        return lens_steps(self.grid_size)

    def _build_ui(self) -> None:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        container = QWidget()
        root = QVBoxLayout(container)
        root.setContentsMargins(20, 20, 20, 20)
        root.setSpacing(12)
        scroll.setWidget(container)
        self.setCentralWidget(scroll)

        header = QHBoxLayout()
        header.addWidget(_label("DICOM Explorer", "title"), 1)
        self.open_btn = QPushButton(tr("📂 فتح ملف DICOM أو ZIP (Ctrl+O)"))
        self.open_btn.setProperty("kind", "primary")
        self.open_btn.clicked.connect(self.choose_file)
        header.addWidget(self.open_btn)
        root.addLayout(header)

        self.status_lbl = _label(tr("اسحب وأفلت ملف DICOM أو ZIP هنا أو اضغط Ctrl+O لاختيار ملف."))
        self.status_lbl.setProperty("tone", "info")
        root.addWidget(self.status_lbl)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        root.addWidget(self.progress)

        self.workspace = QWidget()
        self.workspace.setVisible(False)
        ws_lay = QVBoxLayout(self.workspace)
        ws_lay.setContentsMargins(0, 0, 0, 0)
        ws_lay.setSpacing(12)

        ws_lay.addWidget(_label(tr("السياق المختصر"), "h2"))
        self.context_lbl = _label("", "report")
        ws_lay.addWidget(self.context_lbl)

        self.summary_title = _label(tr("ملخص الشرائح والسلاسل"), "h2")
        self.summary_lbl = _label("", "report")
        ws_lay.addWidget(self.summary_title)
        ws_lay.addWidget(self.summary_lbl)

        body = QGridLayout()
        body.setHorizontalSpacing(18)

        left = QVBoxLayout()
        left.addWidget(_label(tr("خريطة الشريحة وعدسة الفحص"), "h2"))
        self.map_view = RegionMapView()
        left.addWidget(self.map_view)
        self.patient_toggle = QCheckBox(tr("☑ إظهار بيانات المريض (Alt+P)"))
        self.patient_toggle.setChecked(False)
        self.patient_toggle.toggled.connect(self._toggle_patient)
        left.addWidget(self.patient_toggle)
        self.patient_lbl = _label("", "report")
        self.patient_lbl.setVisible(False)
        left.addWidget(self.patient_lbl)
        left.addStretch(1)

        right = QVBoxLayout()
        right.addWidget(_label(tr("الوصف التفصيلي للموضع"), "h2"))
        self.region_lbl = _label("", "report")
        right.addWidget(self.region_lbl)

        nav = QHBoxLayout()
        self.prev_slice_btn = QPushButton(tr("الشريحة السابقة (Page Up)"))
        self.prev_slice_btn.clicked.connect(lambda: self.change_slice(-1))
        self.slice_lbl = _label("")
        self.next_slice_btn = QPushButton(tr("الشريحة التالية (Page Down)"))
        self.next_slice_btn.clicked.connect(lambda: self.change_slice(1))
        nav.addWidget(self.prev_slice_btn)
        nav.addWidget(self.slice_lbl, 1)
        nav.addWidget(self.next_slice_btn)
        right.addLayout(nav)

        btns = QGridLayout()
        self.whole_btn = QPushButton(tr("👁 وصف الشريحة كاملة (V)"))
        self.whole_btn.setCheckable(True)
        self.whole_btn.clicked.connect(self.toggle_whole_slice_mode)
        self.desc_btn = QPushButton(tr("🔊 قراءة وصف الموضع (D)"))
        self.desc_btn.clicked.connect(self.speak_current_region)
        self.play_btn = QPushButton(tr("⏸ تشغيل / إيقاف مؤقت (P)"))
        self.play_btn.clicked.connect(self.speaker.replay_or_toggle)
        self.stop_btn = QPushButton(tr("⏹ إيقاف الصوت (Esc)"))
        self.stop_btn.clicked.connect(self.speaker.stop)
        self.grid_btn = QPushButton(tr("🔎 تغيير حجم العدسة: {v0} (G)", v0=grid_level_label(self.grid_size)))
        self.grid_btn.clicked.connect(self.cycle_grid)
        self.jump_btn = QPushButton(tr("🎯 القفز لأكبر فرق (J)"))
        self.jump_btn.clicked.connect(self.jump_largest_asymmetry)
        self.cmp_btn = QPushButton(tr("📊 مقارنة السلاسل (C)"))
        self.cmp_btn.clicked.connect(self.compare_sequences)
        self.replay_btn = QPushButton(tr("🔁 إعادة الملخص (R)"))
        self.replay_btn.clicked.connect(self.speak_summary)
        self.bm_btn = QPushButton(tr("🔖 تعليم الشريحة (B)"))
        self.bm_btn.setCheckable(True)
        self.bm_btn.clicked.connect(self.toggle_bookmark)
        self.prev_bm_btn = QPushButton(tr("⏮ الشريحة المعلّمة السابقة (Shift+N)"))
        self.prev_bm_btn.clicked.connect(self.jump_prev_bookmark)
        self.next_bm_btn = QPushButton(tr("⏭ الشريحة المعلّمة التالية (N)"))
        self.next_bm_btn.clicked.connect(self.jump_next_bookmark)
        self.help_btn = QPushButton(tr("❓ الاختصارات (F1)"))
        self.help_btn.clicked.connect(self.show_shortcuts)

        btns.addWidget(self.whole_btn, 0, 0)
        btns.addWidget(self.bm_btn, 0, 1)
        btns.addWidget(self.prev_bm_btn, 1, 0)
        btns.addWidget(self.next_bm_btn, 1, 1)
        btns.addWidget(self.desc_btn, 2, 0)
        btns.addWidget(self.play_btn, 2, 1)
        btns.addWidget(self.stop_btn, 3, 0)
        btns.addWidget(self.grid_btn, 3, 1)
        btns.addWidget(self.jump_btn, 4, 0)
        btns.addWidget(self.cmp_btn, 4, 1)
        btns.addWidget(self.replay_btn, 5, 0)
        btns.addWidget(self.help_btn, 5, 1)
        right.addLayout(btns)
        right.addStretch(1)

        body.addLayout(left, 0, 0)
        body.addLayout(right, 0, 1)
        body.setColumnStretch(0, 5)
        body.setColumnStretch(1, 7)
        ws_lay.addLayout(body)
        root.addWidget(self.workspace)
        root.addStretch(1)

    def _setup_shortcuts(self) -> None:
        # Leave Enter, Return, and Space completely free for standard Qt button/checkbox activation
        QShortcut(QKeySequence("Ctrl+O"), self, self.choose_file)
        QShortcut(QKeySequence(Qt.Key.Key_Up), self, lambda: self.move_region(-1, 0))
        QShortcut(QKeySequence(Qt.Key.Key_Down), self, lambda: self.move_region(1, 0))
        QShortcut(QKeySequence(Qt.Key.Key_Left), self, lambda: self.move_region(0, 1 if is_arabic() else -1))
        QShortcut(QKeySequence(Qt.Key.Key_Right), self, lambda: self.move_region(0, -1 if is_arabic() else 1))
        QShortcut(QKeySequence("V"), self, self.toggle_whole_slice_mode)
        QShortcut(QKeySequence("B"), self, self.toggle_bookmark)
        QShortcut(QKeySequence("N"), self, self.jump_next_bookmark)
        QShortcut(QKeySequence("Shift+N"), self, self.jump_prev_bookmark)
        QShortcut(QKeySequence("D"), self, self.speak_current_region)
        QShortcut(QKeySequence("P"), self, self.speaker.replay_or_toggle)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, self.speaker.stop)
        QShortcut(QKeySequence(Qt.Key.Key_PageUp), self, lambda: self.change_slice(-1))
        QShortcut(QKeySequence(Qt.Key.Key_PageDown), self, lambda: self.change_slice(1))
        QShortcut(QKeySequence("Shift+PgUp"), self, lambda: self.change_slice(-10))
        QShortcut(QKeySequence("Shift+PgDown"), self, lambda: self.change_slice(10))
        QShortcut(QKeySequence("G"), self, self.cycle_grid)
        QShortcut(QKeySequence("J"), self, self.jump_largest_asymmetry)
        QShortcut(QKeySequence("C"), self, self.compare_sequences)
        QShortcut(QKeySequence("R"), self, self.speak_summary)
        QShortcut(QKeySequence("Alt+P"), self, lambda: self.patient_toggle.toggle())
        QShortcut(QKeySequence("+"), self, lambda: self._change_rate(20))
        QShortcut(QKeySequence("="), self, lambda: self._change_rate(20))
        QShortcut(QKeySequence("-"), self, lambda: self._change_rate(-20))
        QShortcut(QKeySequence("F1"), self, self.show_shortcuts)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if urls and Path(urls[0].toLocalFile()).suffix.lower() in (".dcm", ".dicom", ".zip"):
                event.acceptProposedAction()
                return
        event.ignore()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if os.path.isfile(path):
                self.open_path(path)

    def choose_file(self) -> None:
        filt = tr("ملفات الأشعة والمحفوظات (*.dcm *.DCM *.dicom *.zip *.ZIP);;جميع الملفات (*.*)")
        path, _ = QFileDialog.getOpenFileName(self, tr("اختر ملف DICOM أو ZIP"), "", filt)
        if path:
            self.open_path(path)

    def open_path(self, path: str) -> None:
        if not path or not os.path.isfile(path):
            return
        self.speaker.stop()
        self.progress.setVisible(True)
        self.open_btn.setEnabled(False)
        self.status_lbl.setProperty("tone", "info")
        self.status_lbl.setText(tr("جارٍ قراءة الفحص وتحليل المناطق..."))
        self._task = run_task(load_study, path, on_done=self._on_loaded, on_error=self._on_error)

    def _on_error(self, error) -> None:
        self.progress.setVisible(False)
        self.open_btn.setEnabled(True)
        msg = str(error) if isinstance(error, DicomLoadError) else tr("تعذّر فتح الملف أو قراءة بيانات DICOM.")
        self.status_lbl.setProperty("tone", "error")
        self.status_lbl.setText(msg)
        self.speaker.say(msg)

    def _on_loaded(self, study: StudyData) -> None:
        self.progress.setVisible(False)
        self.open_btn.setEnabled(True)
        self.study = study
        self.slice_idx = len(study.slices) // 2 if len(study.slices) > 1 else 0
        self.region_row = self.steps // 2
        self.region_col = self.steps // 2
        self.whole_slice_mode = False
        self.bookmarks.clear()
        self.whole_btn.setChecked(False)
        self.bm_btn.setChecked(False)
        self.workspace.setVisible(True)
        self.patient_toggle.setChecked(False)
        self._refresh_view()
        self.speak_summary()

    def _refresh_view(self) -> None:
        if not self.study:
            return
        rec = self.study.slices[self.slice_idx]
        prev_rec = self.study.slices[self.slice_idx - 1] if self.slice_idx > 0 else None
        opp_breast = opposite_breast_mean_for(self.study, rec)
        reg = analyze_focus(
            rec,
            self.grid_size,
            self.region_row,
            self.region_col,
            prev_rec=prev_rec,
            opposite_breast_mean=opp_breast,
            study=self.study,
            slice_idx=self.slice_idx,
        )
        self.current_region = reg
        self.current_whole_slice = describe_whole_slice(
            rec,
            opposite_breast_mean=opp_breast,
            study=self.study,
            slice_idx=self.slice_idx,
        )

        self.context_lbl.setText(quick_context_text(rec))
        multi = len(self.study.slices) > 1
        self.summary_title.setVisible(multi)
        self.summary_lbl.setVisible(multi)
        if multi:
            self.summary_lbl.setText(study_summary_text(self.study, self.grid_size))

        self.slice_lbl.setText(tr("الشريحة {v0} من {v1}", v0=self.slice_idx + 1, v1=len(self.study.slices)))
        self.prev_slice_btn.setEnabled(self.slice_idx > 0)
        self.next_slice_btn.setEnabled(self.slice_idx < len(self.study.slices) - 1)
        self.grid_btn.setText(tr("🔎 تغيير حجم العدسة: {v0} (G)", v0=grid_level_label(self.grid_size)))
        self.whole_btn.setChecked(self.whole_slice_mode)
        self.bm_btn.setChecked(self.slice_idx in self.bookmarks)

        if self.whole_slice_mode:
            self.region_lbl.setText(self.current_whole_slice)
            self.region_lbl.setAccessibleName(tr("وصف الشريحة كاملة"))
            self.status_lbl.setText(tr("وضع وصف الشريحة كاملة — الشريحة {v0} من {v1}", v0=self.slice_idx + 1, v1=len(self.study.slices)))
        else:
            self.region_lbl.setText(reg.description)
            self.region_lbl.setAccessibleName(reg.label)
            self.status_lbl.setText(tr("الانتقال إلى {v0}", v0=reg.label))

        self.map_view.update_slice(rec.image, reg.bounds)

        p = rec.patient
        p_lines = []
        for k, label_ar in (("name", "الاسم"), ("id", "رقم الملف"), ("age", "العمر"), ("sex", "الجنس")):
            if p.get(k):
                p_lines.append(f"{tr(label_ar)}: {p[k]}")
        self.patient_lbl.setText("\n".join(p_lines) or tr("لا تتوفر بيانات مريض مستخرجة."))

    def _toggle_patient(self, checked: bool) -> None:
        self.patient_lbl.setVisible(checked)

    def toggle_bookmark(self) -> None:
        if not self.study:
            return
        if self.slice_idx in self.bookmarks:
            self.bookmarks.remove(self.slice_idx)
            msg = tr("تمت إزالة العلامة من الشريحة {v0}.", v0=self.slice_idx + 1)
        else:
            self.bookmarks.add(self.slice_idx)
            msg = tr("تمت إضافة علامة على الشريحة {v0}.", v0=self.slice_idx + 1)
        self.bm_btn.setChecked(self.slice_idx in self.bookmarks)
        self.status_lbl.setText(msg)
        self.speaker.say(msg)

    def _jump_bookmark(self, step: int) -> None:
        if not self.study:
            return
        if not self.bookmarks:
            msg = tr("لا توجد شرائح معلّمة بعد.")
            self.status_lbl.setText(msg)
            self.speaker.say(msg)
            return
        ordered = sorted(self.bookmarks)
        if step > 0:
            target = next((i for i in ordered if i > self.slice_idx), ordered[0])
        else:
            target = next((i for i in reversed(ordered) if i < self.slice_idx), ordered[-1])
        self.slice_idx = target
        self._refresh_view()
        self.speak_active_description()

    def jump_next_bookmark(self) -> None:
        self._jump_bookmark(1)

    def jump_prev_bookmark(self) -> None:
        self._jump_bookmark(-1)

    def toggle_whole_slice_mode(self) -> None:
        if not self.study:
            return
        self.whole_slice_mode = not self.whole_slice_mode
        self._refresh_view()
        self.speak_active_description()

    def move_region(self, dr: int, dc: int) -> None:
        if not self.study:
            return
        max_idx = self.steps - 1
        nr = max(0, min(max_idx, self.region_row + dr))
        nc = max(0, min(max_idx, self.region_col + dc))
        if nr == self.region_row and nc == self.region_col and not self.whole_slice_mode:
            return
        self.whole_slice_mode = False
        self.region_row, self.region_col = nr, nc
        self._refresh_view()
        self.speak_current_region()

    def change_slice(self, delta: int) -> None:
        if not self.study:
            return
        ns = max(0, min(len(self.study.slices) - 1, self.slice_idx + delta))
        if ns == self.slice_idx:
            return
        self.slice_idx = ns
        self._refresh_view()
        self.speak_active_description()

    def cycle_grid(self) -> None:
        if not self.study:
            return
        self.whole_slice_mode = False
        self.grid_level_idx = (self.grid_level_idx + 1) % len(GRID_LEVELS)
        self.region_row = self.steps // 2
        self.region_col = self.steps // 2
        self._refresh_view()
        self.speaker.say(grid_level_label(self.grid_size))

    def jump_largest_asymmetry(self) -> None:
        if not self.study:
            return
        best = find_largest_asymmetry(self.study, grid_size=self.grid_size)
        if best is None:
            return
        self.whole_slice_mode = False
        self.slice_idx, self.region_row, self.region_col = best[0], best[1], best[2]
        self._refresh_view()
        self.speak_current_region()

    def compare_sequences(self) -> None:
        if not self.study:
            return
        text = compare_region_across_series(self.study, self.region_row, self.region_col, self.grid_size)
        if not text:
            text = tr("لا توجد سلاسل متعددة للمقارنة في هذا الفحص.")
        self.region_lbl.setText(text)
        self.speaker.say(text)

    def speak_active_description(self) -> None:
        if self.whole_slice_mode and self.current_whole_slice:
            self.speaker.say(self.current_whole_slice)
        else:
            self.speak_current_region()

    def speak_current_region(self) -> None:
        if self.current_region is not None:
            self.speaker.say(self.current_region.description)

    def speak_summary(self) -> None:
        if not self.study:
            return
        text = study_summary_text(self.study, self.grid_size) if len(self.study.slices) > 1 else quick_context_text(self.study.slices[0])
        self.speaker.say(text)

    def _change_rate(self, delta: int) -> None:
        rate = self.speaker.set_rate(delta)
        self.status_lbl.setText(tr("سرعة الصوت: {v0}", v0=rate))

    def show_shortcuts(self) -> None:
        text = (
            "Ctrl+O: فتح ملف DICOM أو ZIP\n"
            "V: تبديل وضع وصف الشريحة كاملة\n"
            "B: تعليم / إلغاء تعليم الشريحة الحالية\n"
            "N: الانتقال للشريحة المعلّمة التالية\n"
            "Shift+N: الانتقال للشريحة المعلّمة السابقة\n"
            "↑ ↓ ← →: تحريك عدسة الفحص وقراءة الموضع\n"
            "Page Up / Page Down: الشريحة السابقة / التالية\n"
            "Shift + Page Up / Page Down: القفز 10 شرائح للخلف أو للأمام\n"
            "Enter / Space: تفعيل الأزرار ومربع الاختيار\n"
            "D: إعادة قراءة وصف الموضع الحالي\n"
            "P: تشغيل / إيقاف مؤقت للصوت\n"
            "Esc: إيقاف الصوت\n"
            "G: تغيير حجم العدسة (واسع / متوسط / دقيق)\n"
            "J: القفز لأكبر فرق بين الجانبين\n"
            "C: مقارنة السلاسل (MRI)\n"
            "R: إعادة الملخص\n"
            "Alt+P: إظهار / إخفاء بيانات المريض\n"
            "+ / -: سرعة الصوت"
            if is_arabic()
            else "Ctrl+O: Open DICOM/ZIP\n"
            "V: Toggle Whole-Slice Overview\n"
            "B: Bookmark / unbookmark current slice\n"
            "N: Jump to next bookmarked slice\n"
            "Shift+N: Jump to previous bookmarked slice\n"
            "Arrows: Slide Focus Lens & describe\n"
            "Page Up / Down: Previous / Next slice\n"
            "Shift + Page Up / Down: Jump 10 slices back or forward\n"
            "Enter / Space: Activate buttons & checkbox\n"
            "D: Describe current focus\n"
            "P: Play / Pause audio\n"
            "Esc: Stop audio\n"
            "G: Focus Lens size (Wide / Medium / Fine)\n"
            "J: Jump to largest asymmetry\n"
            "C: Compare sequences\n"
            "R: Replay summary\n"
            "Alt+P: Toggle patient details\n"
            "+ / -: Speech rate"
        )
        QMessageBox.information(self, tr("اختصارات DICOM Explorer"), text)
