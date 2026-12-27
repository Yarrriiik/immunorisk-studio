"""Standalone, paginated A4 reports from immutable web snapshots."""
import io
import json
import re
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Drawing, Rect, Line
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import CondPageBreak, PageBreak, SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

from report_generator import _register_cyrillic_fonts
from .domain import NAMES


def display_number(value):
    if 0 < abs(value) < 0.005:
        return ("−" if value < 0 else "") + f"{abs(value):.3g}".replace(".", ",")
    return f"{value:.2f}".replace(".", ",")


def percent(value):
    if 0 < value < 0.00005:
        return "<0,01%"
    if 0.99995 <= value < 1:
        return ">99,99%"
    return display_number(value * 100) + "%"


def prediction_text(pred):
    if pred["task"] == "regression":
        return f"Прогноз SOFA (баллы): {display_number(pred['value'])}"
    if pred["task"] == "classification":
        return (f"Класс: {pred['predicted_label']}. Вероятность класса 1: "
                f"{percent(pred['positive_probability'])}. Порог: {percent(pred['threshold'])}. "
                "Сравнение выполнено до округления.")
    distribution = ", ".join(f"{p['label']} — {percent(p['probability'])}" for p in pred["probabilities"])
    return f"Класс: {pred['predicted_label']}. Вероятности: {distribution}"


def difference_text(before, after):
    if after["task"] == "regression":
        return display_number(after["value"] - before["value"]) + " балла"
    if after["task"] == "classification":
        return display_number((after["positive_probability"] - before["positive_probability"]) * 100) + " п. п."
    old = {item["label"]: item["probability"] for item in before["probabilities"]}
    return ", ".join(f"группа {group(item['label'])}: {display_number((item['probability'] - old[item['label']]) * 100)} п. п."
                     if item["label"] in old else f"группа {group(item['label'])}: нет исходной оценки"
                     for item in after["probabilities"])


def explanations(snapshot):
    exp = snapshot.get("experiment")
    shared = snapshot["input"].get("shared_only")
    if snapshot.get("explanation"):
        used = exp["used"] if shared else snapshot["quality"]["filled_feature_names"]
        yield "CatBoost", snapshot["model"]["id"], snapshot["explanation"], used, snapshot["quality"]["total_count"]
    if exp and exp.get("explanation"):
        yield exp["name"], exp["id"], exp["explanation"], exp["used"], exp["total"]



BLUE = "#204CDE"
INK = "#16233C"
MUTED = "#475975"
LINE = "#D6DEED"
LIGHT = "#EDF3FF"
WHITE = "#FFFFFF"
WIDTH = A4[0] - 96
LIMITS_FILE = Path(__file__).resolve().parents[2] / "frontend/src/studyLimits.json"


def group(label):
    return re.sub(r"^ПостКовид_(\d+)$", r"\1", str(label), flags=re.I)


def field_name(key):
    return {"лет": "Возраст (лет)", "age": "Возраст (age)", "sex": "Пол (sex)"}.get(key, key)


def models(s):
    exp = s.get("experiment")
    mode = s["input"].get("model_mode", "original")
    if mode != "experimental":
        count = len(exp["used"]) if s["input"].get("shared_only") else s["quality"]["filled_count"]
        yield "CatBoost", s["prediction"], count, s["quality"]["total_count"]
    if exp:
        yield exp["name"], exp["prediction"], len(exp["used"]), exp["total"]


def headline(pred):
    if pred["task"] == "regression":
        return display_number(pred["value"]), "SOFA · баллы"
    label = pred["predicted_label"]
    if pred["task"] == "classification":
        decision = "да" if label == 1 else "нет"
        return percent(pred["positive_probability"]), (
            f"Резистентность: {decision} (класс {label}) · порог {percent(pred['threshold'])}")
    score = next((p["probability"] for p in pred["probabilities"] if p["label"] == label), None)
    return "Группа " + group(label), "Вероятность группы " + percent(score) if score is not None else "Выбор модели"


def stability_text(s, check):
    if check["status"] != "ready":
        return "Недостаточно данных" if check["status"] == "insufficient" else "Проверка недоступна"
    pred = s["experiment"]["prediction"] if check["source"] == "experimental" else s["prediction"]
    n = check["omissions"] + check["variations"]
    amount = check["max_shift"]
    if pred["task"] == "regression":
        return f"Сдвиг до {display_number(amount)} балла SOFA · проверок {n}"
    target = "резистентности" if pred["task"] == "classification" else "группы " + group(pred["predicted_label"])
    decision = (f"Выбор менялся в {check['flips']} из {n} проверок." if check["flips"]
                else f"Во всех проверках ({n}) выбор сохранился.")
    return f"Сдвиг вероятности {target} до {display_number(amount * 100)} п. п. {decision}"


class Report:
    def __init__(self):
        self.normal, self.bold = _register_cyrillic_fonts()
        if self.normal == "Helvetica":
            path = Path(__file__).resolve().parents[2] / "frontend/public/assets/manrope.ttf"
            pdfmetrics.registerFont(TTFont("ImmunoriskManrope", str(path)))
            self.normal = self.bold = "ImmunoriskManrope"
        self.story = []

    def p(self, text, size=10, color=INK, bold=False, gap=0, follow=False):
        style = ParagraphStyle("report", fontName=self.bold if bold else self.normal,
                               fontSize=size, leading=size * 1.32, textColor=colors.HexColor(color),
                               spaceAfter=gap, keepWithNext=follow, allowOrphans=False)
        return Paragraph(escape(str(text)), style)

    def title(self, text):
        self.story.extend([Spacer(1, 13), self.p(text, 15, bold=True, gap=6, follow=True)])

    def note(self, text):
        self.story.append(self.p(text, 9.5, MUTED, gap=4))

    def table(self, rows, widths, header=False, padding=5, background=None):
        commands = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), padding),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), padding),
                    ("LINEBELOW", (0, 0), (-1, -1), .45, colors.HexColor(LINE))]
        if background or header:
            commands.append(("BACKGROUND", (0, 0), (-1, -1 if background else 0),
                             colors.HexColor(background or LIGHT)))
        return Table(rows, colWidths=widths, repeatRows=int(header), style=TableStyle(commands),
                     splitInRow=1, hAlign="LEFT")

    def frame(self, canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor(BLUE))
        for radius in (3, 6, 9):
            canvas.circle(57, 799, radius)
        canvas.setFillColor(colors.HexColor(INK))
        canvas.setFont(self.bold, 11)
        canvas.drawString(75, 795, "IMMUNORISK  /  STUDIO")
        canvas.setFont(self.normal, 9)
        canvas.drawRightString(A4[0]-48, 795, "ИССЛЕДОВАТЕЛЬСКИЙ ОТЧЁТ")
        canvas.setStrokeColor(colors.HexColor(LINE))
        for y in (780, 54):
            canvas.line(48, y, A4[0]-48, y)
        canvas.setFillColor(colors.HexColor(MUTED))
        canvas.drawString(48, 35, "Учебная система. Прогноз модели не является клинической рекомендацией.")
        canvas.setFillColor(colors.HexColor(BLUE))
        canvas.setFont(self.bold, 10)
        canvas.drawRightString(A4[0]-48, 35, f"{doc.page:02d}")
        canvas.restoreState()

    def overview(self, record, parent, appendix):
        s = record["snapshot"]
        data = s["input"]
        answers = list(models(s))
        task = s["prediction"]["task"]
        kind = "Сценарий" if record["kind"] == "scenario" else "Исходный анализ"
        date = datetime.fromisoformat(s["created_at"].replace("Z", "+00:00"))
        stamp = date.strftime("%d.%m.%Y  ·  %H:%M %Z").strip()
        prefix = "Для сравнения  /  " if appendix else ""
        self.context = prefix + kind
        self.story.extend([self.p(prefix + kind + "    /    " + stamp, 10, BLUE, True, 9),
                           self.p(NAMES[data["cohort"]], 27, bold=True, gap=4),
                           self.p("Кейс  /  " + data["case_id"], 10, MUTED, gap=14)])
        titles = {"regression": "Прогноз по шкале SOFA",
                  "classification": "Резистентность при втором измерении",
                  "multiclass": "Группа в исследовании IL-2"}
        self.story.append(self.p(titles[task], 15, bold=True, gap=8))
        cells = []
        for name, pred, count, total in answers:
            value, meaning = headline(pred)
            version = "Исходная" if name == "CatBoost" else "Экспериментальная"
            cells.append([self.p(version + "  /  " + name, 9, WHITE, True, 4), self.p(value, 30, WHITE, True, 4),
                          self.p(meaning, 10, WHITE, gap=6),
                          self.p(f"Использовано полей: {count} из {total}", 9, WHITE)])
        self.story.extend([self.table([cells], [WIDTH/len(cells)]*len(cells), padding=15, background=BLUE),
                           Spacer(1, 10)])
        if task == "regression":
            self.note("SOFA отражает нарушения работы шести систем органов. Модель оценивает сумму "
                      "баллов, поэтому прогноз может быть дробным.")
            ref = data["reference"].get("sofa")
            if ref is not None:
                self.note(f"Наблюдаемая SOFA: {display_number(ref)}. Это значение служит только для сравнения.")
                self.note("Прогноз минус наблюдаемый балл: " + " · ".join(
                    f"{name} {display_number(pred['value'] - ref)}" for name, pred, _, _ in answers))
        elif task == "classification":
            self.note("Процент показывает вероятность резистентности по оценке модели. Если она достигает "
                      "порога, модель выбирает класс 1 (да), иначе класс 0 (нет). Сравнение идёт до округления.")
        else:
            self.note("Номер группы не отражает тяжесть состояния. Медицинская расшифровка групп не подтверждена.")
            rows = [[self.p("Группа", 9, BLUE, True)] + [self.p(a[0], 9, BLUE, True) for a in answers]]
            distributions = [{p["label"]: p["probability"] for p in a[1]["probabilities"]} for a in answers]
            for label in dict.fromkeys(k for d in distributions for k in d):
                rows.append([self.p(group(label), 9)] + [self.p(percent(d[label]) if label in d else "Нет данных", 9)
                                                   for d in distributions])
            self.story.append(self.table(rows, [84]+[(WIDTH-84)/len(answers)]*len(answers), True, 2))
        if not appendix:
            limits = json.loads(LIMITS_FILE.read_bytes())[data["cohort"]]
            self.story.extend([Spacer(1, 6), self.table([[
                [self.p("Ограничения исследования", 9, BLUE, True, 3),
                 self.p(limits["headline"] + " " + limits["evidence"], 9, INK, gap=3),
                 self.p(limits["meaning"], 9, MUTED)]
            ]], [WIDTH], padding=8, background=LIGHT)])
        if parent:
            self.title("Что изменилось в сценарии")
            for old, new in zip(models(parent["snapshot"]), answers):
                change = "Ответ не изменился." if old[1] == new[1] else "Изменение: " + difference_text(old[1], new[1])
                self.note(new[0] + " · было " + headline(old[1])[0] + ". " + change)
            self.note("Разница рассчитана до округления. Изменение прогноза не доказывает эффект лечения.")
        if len(answers) == 2:
            self.title("Сравнение моделей")
            scope = "Только общие поля" if data.get("shared_only") else "Все доступные поля каждой модели"
            self.note(scope + ". Разница до округления не показывает, какая модель точнее.")
            delta = "Экспериментальная − CatBoost: " + difference_text(answers[0][1], answers[1][1])
            if task != "regression":
                same = answers[0][1]["predicted_label"] == answers[1][1]["predicted_label"]
                delta += " Выбор совпал." if same else " Выбор различается."
            self.note(delta.replace(" п. п.", " п. п."))
        if task != "regression":
            self.note("Проценты не измеряют точность прогноза. Рост с 20% до 25% даёт 5 процентных пунктов (п. п.).")
        if s.get("stability"):
            self.title("Устойчивость прогноза")
            self.note("Проверка показывает, насколько меняется ответ при пропуске или изменении одного показателя.")
            for check in s["stability"]:
                name = s["experiment"]["name"] if check["source"] == "experimental" else "CatBoost"
                self.note(name + " · " + stability_text(s, check))
        reports = s["quality"].get("reports", [])
        outside = {field for r in reports for field in r["below"] + r["above"]}
        flagged = [i["field"] for i in s["quality"].get("issues", []) if i["code"] == "source_review"]
        if any(r.get("approximate") for r in reports):
            self.note("В переносимой версии диапазоны расширены при округлении. Небольшие отклонения могут быть незаметны.")
        warnings = []
        if outside:
            warnings.append(f"Вне диапазонов выборки: {len(outside)}. Сверьте значения и единицы измерения.")
        if flagged:
            warnings.append("Сверьте с источником: " + ", ".join(map(field_name, flagged)) + ".")
        if any(count < total for _, _, count, total in answers):
            warnings.append("Профиль неполный. Устойчивый ответ тоже может быть ошибочным.")
        if warnings:
            self.story.append(self.p(" ".join(warnings), 9.5, BLUE, True))

    def section(self, s, title):
        self.story.extend([CondPageBreak(555), Spacer(1, 6), self.p(self.context + "   /   " + NAMES[s["input"]["cohort"]] + "   /   " + s["input"]["case_id"],
                                               9, BLUE, True, 6), self.p(title, 21, bold=True, gap=8)])

    def contributions(self, s):
        self.section(s, "Что повлияло на прогноз")
        self.note("Плюс повышает начальную оценку модели, минус снижает. Здесь до пяти крупнейших вкладов "
                  "по величине. Длина полосы сравнивает их внутри одной модели. Вклады не доказывают причинную связь.")
        details = list(explanations(s))
        for name, _, exp, used, _ in details:
            self.title(name)
            scale = "баллы SOFA" if exp["label"] is None else (
                f"внутренняя оценка для класса {exp['label']} до перевода в вероятность, не проценты")
            self.note(f"Шкала: {scale}. База {display_number(exp['base'])} · с учётом всех вкладов {display_number(exp['score'])}.")
            values = sorted(exp["contributions"].items(), key=lambda pair: -abs(pair[1]))[:5]
            peak = max((abs(v) for _, v in values), default=0) or 1
            rows = []
            for key, value in values:
                status = "" if key in used else " (исключено)" if s["input"]["values"].get(key) is not None else " (пропуск)"
                bar = Drawing(148, 14)
                width = 72 * abs(value) / peak
                color = BLUE if value > 0 else MUTED
                bar.add(Rect(74 if value > 0 else 74-width, 3, width, 8,
                             strokeColor=None, fillColor=colors.HexColor(color)))
                bar.add(Line(74, 0, 74, 14, strokeColor=colors.HexColor(INK), strokeWidth=.55))
                signed = ("+" if value > 0 else "") + display_number(value)
                rows.append([self.p(field_name(key)+status, 9), bar, self.p(signed, 10, color, True)])
            if rows:
                self.story.append(self.table(rows, [WIDTH-240, 162, 78], padding=4))
        if not details:
            self.note("В сохранённом расчёте нет данных о вкладах показателей.")
        self.title("Качество исходных данных")
        self.note("Диапазоны описывают выборку исследования и не задают медицинские нормы.")
        if not s["quality"].get("reports"):
            self.note("В этом расчёте проверка диапазонов не сохранена.")
        for report in s["quality"].get("reports", []):
            checked = report["used"] - len(report["unchecked"])
            source = "Размеченная выборка" if report["method"] == "catboost" else "Обучающая выборка"
            detail = (f"{source}, строк: {report['reference_rows']}. Сверено полей: {checked} из {report['used']}."
                      if report["reference_rows"] is not None else "Диапазоны не проверены.")
            self.story.append(self.p(report["name"] + " · " + detail, 9, bold=True, gap=3))
            for key, title in [("missing", "Пропуски среди ведущих полей"), ("withheld", "Вне режима сравнения"),
                               ("below", "Ниже диапазона"), ("above", "Выше диапазона")]:
                if report[key]:
                    self.note(title + " — " + ", ".join(map(field_name, report[key])))
        for issue in s["quality"].get("issues", []):
            if issue["code"] == "source_review":
                self.note("Сверьте с источником · " + field_name(issue.get("field") or "") + ". " + issue["message"])

    def inputs(self, record, parent):
        s = record["snapshot"]
        self.section(s, "Данные расчёта")
        exp = s.get("experiment")
        if exp:
            self.note("* Звёздочкой отмечены значения, использованные экспериментальной моделью. "
                      "Для пропущенных числовых значений она использует медианы обучающей выборки.")
        units = s["quality"].get("units", {})
        data = s["input"]["values"]
        previous = parent["snapshot"]["input"]["values"] if parent else {}
        keys = dict.fromkeys([*data, *previous])
        if parent:
            self.note("Изменённые строки выделены синим и приведены первыми.")
        self.note("Пропуск означает отсутствие значения. Единицы указаны там, где они сохранены в расчёте.")
        headings = ["Показатель", "Было", "Сценарий"] if parent else ["Показатель", "Значение"]
        rows = [[self.p(v, 9, BLUE, True) for v in headings]]

        def cell(key, values, unit_map):
            if key not in values:
                return self.p("Нет в профиле", 9, MUTED)
            value = values[key]
            if value is None:
                return self.p("Пропуск", 9, MUTED)
            text = str(value).replace(".", ",") if isinstance(value, float) else str(value)
            return self.p((text + " " + (unit_map.get(key) or "")).strip(), 9)

        changed = {k for k in keys if parent and (k not in data or k not in previous or previous[k] != data[k])}
        for key in sorted(keys, key=lambda k: k not in changed):
            label = field_name(key) + (" *" if exp and key in exp["used"] else "")
            row = [self.p(label, 9, BLUE if key in changed else INK, key in changed)]
            if parent:
                row.append(cell(key, previous, parent["snapshot"]["quality"].get("units", {})))
            rows.append(row + [cell(key, data, units)])
        self.story.append(self.table(rows, [WIDTH-220, 110, 110] if parent else [WIDTH-150, 150], True))
        if s.get("other_scope"):
            scope = "на полном профиле" if s["input"].get("shared_only") else "только на общих полях"
            self.title("Проверка состава данных")
            self.note(f"Дополнительный расчёт CatBoost {scope}. " + prediction_text(s["other_scope"]))
        if s.get("stability"):
            self.title("Как проверяли устойчивость")
            self.note("Поочерёдно убирали показатель или меняли число на 10% (для целой шкалы на единицу). "
                      "Ниже приведены примеры таких проверок. Профиль остался без изменений.")
            for check in s["stability"]:
                if check["status"] != "ready":
                    continue
                name = exp["name"] if check["source"] == "experimental" else "CatBoost"
                self.story.append(self.p(f"{name} · проверок с пропуском: {check['omissions']}, "
                                         f"с изменением: {check['variations']}", 9, bold=True, gap=3))
                for item in check["examples"]:
                    fields = " и ".join(map(field_name, item["fields"]))
                    label = "Без поля " + fields if item["value"] is None else fields + " = " + str(item["value"]).replace(".", ",")
                    pred = item["prediction"]
                    value, meaning = headline(pred)
                    self.note(f"{label}  /  {value} · {meaning}")
        self.title("Сведения о расчёте")
        info = [("Запись", record["id"]), ("Цель", s["model"]["target_col"]),
                ("Схема", s["model"]["contract_hash"])]
        if parent:
            info.append(("Предыдущая запись", parent["id"]))
        if s["input"].get("model_mode") != "experimental":
            info.append(("CatBoost", s["model"]["id"]))
        if exp:
            info.append((exp["name"], exp["id"]))
        self.story.append(self.table([[self.p(k, 8, MUTED), self.p(v, 8)] for k, v in info],
                                     [130, WIDTH-130], padding=3))


def build_pdf(analysis, parent=None):
    report = Report()
    for record in [analysis, parent] if parent else [analysis]:
        appendix = record is parent
        if appendix:
            report.story.append(PageBreak())
        base = None if appendix else parent
        report.overview(record, base, appendix)
        report.contributions(record["snapshot"])
        report.inputs(record, base)
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=42, leftMargin=42, topMargin=72, bottomMargin=60,
                            title="Immunorisk Studio · " + NAMES[analysis["snapshot"]["input"]["cohort"]],
                            author="Immunorisk Studio")
    doc.build(report.story, onFirstPage=report.frame, onLaterPages=report.frame)
    return buffer.getvalue()
