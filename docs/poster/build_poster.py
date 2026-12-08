import base64
import json
from pathlib import Path
from xml.sax.saxutils import escape

import pymupdf
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).resolve().parent
OUT = ROOT.parents[2] / "InventorUA"
QA = ROOT / "sar_data" / "qa" / "poster"
W, H = 420 * 72 / 25.4, 594 * 72 / 25.4
INK, WHITE = "#000000", "#FFFFFF"
GREEN, PALE, LIGHT, LIME = "#CFF6A8", "#E2FFD6", "#BFEFA6", "#DAFBB5"
BODY, LEADING, HEADING = 17, 22, 22
CLASS_COLORS = ["#D1495B", "#C98500", "#2E7D32", "#1F6FB2"]
FONT_FILES = {"regular": "Montserrat-Regular.ttf", "semibold": "Montserrat-SemiBold.ttf", "bold": "Montserrat-Bold.ttf"}
FONT_WEIGHTS = {"regular": 400, "semibold": 600, "bold": 700}
for weight, name in FONT_FILES.items():
    pdfmetrics.registerFont(TTFont(weight, str(ASSETS / "fonts" / name)))


def pct(value):
    return f"{value * 100:.1f}".replace(".", ",") + " %"


class Poster:
    def __init__(self, path):
        self.pdf = canvas.Canvas(str(path), pagesize=(W, H), pageCompression=1)
        self.pdf.setTitle("SARMAN. Класифікація земної поверхні за SAR-даними Sentinel-1")
        self.pdf.setAuthor("Пугач Всеволод Ігорович")
        self.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
                    f'width="420mm" height="594mm" viewBox="0 0 {W:.4f} {H:.4f}">',
                    '<title>SARMAN. Науковий постер</title>']
        styles = []
        for weight, name in FONT_FILES.items():
            data = base64.b64encode((ASSETS / "fonts" / name).read_bytes()).decode()
            styles.append("@font-face{font-family:'Montserrat';font-weight:" + str(FONT_WEIGHTS[weight])
                          + ";src:url('data:font/ttf;base64," + data + "') format('truetype');}")
        self.svg.append("<defs><style>" + "".join(styles) + "</style></defs>")
        self.bounds = []

    def rect(self, x, y, w, h, color, radius=0):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.roundRect(x, H - y - h, w, h, radius, stroke=0, fill=1)
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{color}"/>')

    def text(self, value, x, y, size=BODY, weight="regular", align="left"):
        missing = {ch for ch in value if ord(ch) not in pdfmetrics.getFont(weight).face.charWidths}
        if missing:
            raise ValueError(f"Font lacks glyphs: {missing}")
        self.pdf.setFont(weight, size)
        self.pdf.setFillColor(HexColor(INK))
        width = pdfmetrics.stringWidth(value, weight, size)
        x0 = x - width / 2 if align == "center" else x - width if align == "right" else x
        self.pdf.drawString(x0, H - y - size, value)
        self.bounds.append((value, x0, y, width, size, weight))
        anchor = {"left": "start", "center": "middle", "right": "end"}[align]
        self.svg.append(f'<text x="{x}" y="{y + size}" font-family="Montserrat, sans-serif" font-size="{size}" '
                        f'font-weight="{FONT_WEIGHTS[weight]}" '
                        f'fill="{INK}" text-anchor="{anchor}">{escape(value)}</text>')

    def paragraph(self, text, x, y, width, size=BODY, leading=LEADING, weight="regular"):
        for paragraph in text.split("\n"):
            current = ""
            for word in paragraph.split():
                candidate = f"{current} {word}".strip()
                if current and pdfmetrics.stringWidth(candidate, weight, size) > width:
                    self.text(current, x, y, size, weight)
                    y += leading
                    current = word
                else:
                    current = candidate
            if current:
                if pdfmetrics.stringWidth(current, weight, size) > width + 0.1:
                    raise ValueError(f"Word exceeds paragraph width: {current}")
                self.text(current, x, y, size, weight)
                y += leading
        return y

    def image(self, path, x, y, w, h):
        self.pdf.drawImage(ImageReader(str(path)), x, H - y - h, w, h, mask="auto")
        encoded = base64.b64encode(path.read_bytes()).decode()
        self.svg.append(f'<image x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="none" '
                        f'xlink:href="data:image/png;base64,{encoded}"/>')

    def heading(self, value, x, y, width):
        label_w = pdfmetrics.stringWidth(value, "bold", HEADING)
        if label_w > width - 28:
            raise ValueError(f"Heading exceeds its panel: {value}")
        self.rect(x, y, label_w + 28, 44, WHITE, 12)
        self.text(value, x + 14, y + 8, HEADING, "bold")
        return y + 57

    def save(self, stem):
        for value, x, y, width, size, weight in self.bounds:
            if x < 0 or y < 0 or x + width > W + 0.2 or y + size > H:
                raise ValueError(f"Text outside page: {value}")
            if weight in ("regular", "semibold") and size != BODY:
                raise ValueError(f"Nonuniform body text: {value}")
        self.pdf.showPage()
        self.pdf.save()
        self.svg.append("</svg>")
        stem.with_suffix(".svg").write_text("\n".join(self.svg), encoding="utf-8")


def main():
    OUT.mkdir(exist_ok=True)
    QA.mkdir(parents=True, exist_ok=True)
    card = json.loads((ROOT / "models/sarman_v3_multires.json").read_text(encoding="utf-8"))
    scores = card["metrics"]["test"]
    map_eval = json.loads((ROOT / "models/map_evaluation.json").read_text(encoding="utf-8"))[card["name"]]
    seconds = map_eval["seconds"]
    stem = OUT / "Постер_SARMAN_v3_A2"
    p = Poster(stem.with_suffix(".pdf"))
    p.rect(0, 0, W, H, WHITE)
    left, right, lw, rw = 20, 400, 380, W - 420
    bottom = H - 20

    p.rect(20, 20, W - 40, 288, GREEN)
    p.image(ASSETS / "author_photo.png", 20, 20, 288, 288)
    p.text("SARMAN / СУПУТНИКОВА АНАЛІТИКА", 332, 30)
    title = ["КЛАСИФІКАЦІЯ ТИПІВ ЗЕМНОЇ ПОВЕРХНІ", "ЗА SAR-ДАНИМИ SENTINEL-1",
             "ІЗ ВИКОРИСТАННЯМ ЗГОРТКОВИХ", "НЕЙРОННИХ МЕРЕЖ"]
    for i, line in enumerate(title):
        p.text(line, 332, 60 + 31 * i, 28, "bold")
    p.text("Пугач Всеволод Ігорович, ліцеїст 11 класу", 332, 197)
    p.text("Політехнічний ліцей НТУУ «КПІ», м. Київ", 332, 219)
    p.text("Науковий керівник: Комаров Іван Юрійович, учитель інформатики", 332, 245)
    p.text("Педагогічний керівник: Співак Оксана Анатоліївна, учитель фізики", 332, 271)

    metric_w = (W - 40) / 4
    metrics = [(pct(scores["auto"]["accuracy"]), "Однорідні тестові патчі\nЗбіг із WorldCover"),
               (pct(scores["map"]["accuracy"]), "Тестова карта\nЗі змішаними ділянками"),
               (f"{scores['auto']['macro_f1']:.3f}".replace(".", ","), "Macro-F1 на однорідних тестових патчах"),
               (f"{seconds:.0f} с", "Обробка повного знімка на CPU у цьому експерименті")]
    for i, (number, label) in enumerate(metrics):
        x = 20 + i * metric_w
        p.rect(x, 308, metric_w, 112, PALE if i % 2 == 0 else LIGHT)
        p.text(number, x + 20, 322, weight="semibold")
        p.paragraph(label, x + 20, 347, metric_w - 40)

    p.rect(left, 420, lw, 338, PALE)
    y = p.heading("Мета і дані", left + 20, 440, lw - 40)
    y = p.paragraph("Автоматично визначати забудову, поля та луки, ліс і воду за SAR-даними Sentinel-1 за допомогою CNN.",
                    left + 20, y, lw - 40)
    y += 10
    y = p.paragraph("Sentinel-1C · Київщина\n24 листопада 2025 року · VV + VH", left + 20, y, lw - 40)
    y += 10
    y = p.paragraph("Два набори для експериментів:\n4 424 патчі з ручними мітками;\n14 287 патчів із мітками WorldCover.", left + 20, y, lw - 40)
    if y > 736:
        raise ValueError(f"Dataset panel overflow: {y}")

    p.rect(left, 758, lw, 360, LIGHT)
    y = p.heading("Хід роботи", left + 20, 778, lw - 40)
    steps = [("Пошук і завантаження", "Sentinel-1 через ASF DAAC"),
             ("Калібрування gamma0", "Віднімання теплового шуму"),
             ("Три канали для CNN", "VV дБ, VH дБ і VH/VV дБ"),
             ("Поділ на патчі", "64×64 пікселі ≈ 640×640 м"),
             ("Навчання й аугментація", "Повороти та усереднені патчі"),
             ("Просторовий тест", "Відкладені блоки ≈ 10×10 км")]
    for i, (label, desc) in enumerate(steps, 1):
        p.text(f"{i}. {label}", left + 20, y)
        p.text(desc, left + 42, y + LEADING)
        y += 45
    if y > 1110:
        raise ValueError("Pipeline panel overflow")

    p.rect(left, 1118, lw, 370, PALE)
    p.heading("Чотири класи поверхні", left + 20, 1138, lw - 40)
    labels = [("buildings", "Забудова"), ("plane", "Поля та луки"), ("trees", "Ліс"), ("water", "Вода")]
    for k, (name, label) in enumerate(labels):
        x = left + 28 + (k % 2) * 174
        y = 1200 + (k // 2) * 139
        p.image(ASSETS / f"class_{name}.png", x, y, 112, 112)
        p.rect(x, y + 118, 9, 9, CLASS_COLORS[k])
        p.text(label, x + 15, y + 112)

    p.rect(left, 1488, lw, bottom - 1488, GREEN)
    p.image(ASSETS / "qr_github.png", left + 20, 1512, 94, 94)
    end = p.paragraph("Репозиторій проєкту\ngithub.com/\nSemfayni/SARMAN\nPython · TensorFlow/Keras\nRasterio · Streamlit\nasf_search",
                      left + 132, 1500, lw - 152)
    if end > bottom - 8:
        raise ValueError(f"Repository panel overflow: {end}")
    p.pdf.linkURL("https://github.com/Semfayni/SARMAN", (left + 10, H - bottom + 10, left + lw - 10, H - 1498), relative=0)

    p.rect(right, 420, rw, 548, LIME)
    p.heading("Від SAR-знімка до карти класів", right + 20, 440, rw - 40)
    p.text("Київ і Київське водосховище · Sentinel-1C · 24.11.2025", right + 20, 494)
    p.text("SAR: VV, VH, VV/VH", right + 20, 522)
    p.text("Класифікація SARMAN", right + rw / 2 + 6, 522)
    image_w = rw - 40
    image_h = image_w * 1008 / 2104
    p.image(ASSETS / "fig1_radar_vs_sarman.png", right + 20, 547, image_w, image_h)
    for k, (_, label) in enumerate(labels):
        x = right + 20 + k * image_w / 4
        y = 547 + image_h + 10
        p.rect(x, y + 7, 10, 10, CLASS_COLORS[k])
        p.text(label, x + 16, y)
    end = p.paragraph("Патч 64×64 пікселі ≈ 640×640 м. Крок на цій карті: 320 м.",
                      right + 20, 547 + image_h + 41, image_w)
    if end > 964:
        raise ValueError(f"Map caption overflow: {end}")

    p.rect(right, 968, rw, 270, PALE)
    p.heading("Перевірка на просторових блоках", right + 20, 988, rw - 40)
    p.text("Тест", right + 20, 1046, weight="semibold")
    p.text("Обсяг", right + rw - 240, 1046, weight="semibold")
    p.text("Збіг із мітками", right + rw - 20, 1046, weight="semibold", align="right")
    rows = [("Однорідні патчі · сітка 10 м", scores["auto"]),
            ("Імітація кроку 30 м", scores["auto_30m"]),
            ("Карта зі змішаними ділянками", scores["map"])]
    for i, (label, score) in enumerate(rows):
        y = 1077 + 31 * i
        p.text(label, right + 20, y)
        p.text(f"{score['n']:,}".replace(",", " "), right + rw - 240, y)
        p.text(pct(score["accuracy"]), right + rw - 20, y, weight="semibold", align="right")
    end = p.paragraph("Мітки: ESA WorldCover 2021. Однорідні патчі містять ≥ 75 % одного класу. Імітація 30 м: усереднення потужності 3×3 та інтерполяція до вхідної сітки.",
                      right + 20, 1171, rw - 40)
    if end > 1234:
        raise ValueError(f"Evaluation panel overflow: {end}")

    p.rect(right, 1238, rw, bottom - 1238, LIME)
    p.heading("Застосунок SARMAN", right + 20, 1258, rw - 40)
    p.text("Від супутникового архіву до результату на карті", right + 20, 1313, weight="semibold")
    app_w, app_h = 406, 406 * 2196 / 2964
    p.image(ASSETS / "app_interface.png", right + 20, 1345, app_w, app_h)
    x = right + 450
    features = [("Карта і статистика", "Площі класів у км² та частки території."),
                ("Пошук даних ASF", "VV/VH, GRD та завантаження області OPERA RTC."),
                ("Порівняння дат", "Карта переходів і повзунок «до/після»."),
                ("Експорт і моніторинг", "GeoTIFF, PNG, CSV та перевірка нових знімків.")]
    y = 1343
    for heading, desc in features:
        p.text(heading, x, y)
        y = p.paragraph(desc, x, y + LEADING, rw - 470) + 14
    if y - 14 > bottom - 10:
        raise ValueError(f"Application panel overflow: {y}")
    p.save(stem)

    with pymupdf.open(stem.with_suffix(".pdf")) as doc:
        assert len(doc) == 1
        page = doc[0]
        page.get_pixmap(dpi=300).save(stem.with_suffix(".png"))
        page.get_pixmap(dpi=100).save(QA / "poster-full.png")
        for name, rect in {"header": (0, 0, W, 420), "left": (0, 420, 400, H),
                           "figures": (400, 420, W, 968), "results-app": (400, 968, W, H)}.items():
            page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), clip=pymupdf.Rect(rect)).save(QA / f"poster-{name}.png")
        text = page.get_text()
        assert "97,9 %" in text and "88,6 %" in text
        assert "1 441" in text and "11 072" in text
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    assert span["color"] == 0, span
                    if "Regular" in span["font"] or "SemiBold" in span["font"]:
                        assert abs(span["size"] - BODY) < 0.01, span
                    assert "Montserrat" in span["font"], span
        print(f"A2 poster: 420 x 594 mm. Body: Montserrat Regular {BODY} pt, black.")
        print(f"Headings: Montserrat Bold {HEADING} pt; title: 28 pt; emphasis: SemiBold {BODY} pt.")
        print(f"Exported PDF, 300 dpi PNG and editable SVG. {len(text.split())} words.")
    print(stem.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
