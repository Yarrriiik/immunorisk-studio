"""Bounded single-row imports; previews never run a model."""
import csv
import io
import json
import zipfile
from datetime import date, datetime
from openpyxl import load_workbook
from .domain import Problem, issue, normalize, schema
from .models import Input

MAX_BYTES = 2_000_000
MAX_ROWS = 1000
MAX_COLUMNS = 1500


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate column")
        result[key] = value
    return result


def table(headers, rows):
    headers = [str(h).strip() if h is not None else "" for h in headers]
    if not headers or any(not h for h in headers) or len(set(headers)) != len(headers) or len(headers)>MAX_COLUMNS:
        raise Problem(422, "invalid_columns", "Заголовки должны быть непустыми и уникальными; максимум 1500 столбцов.")
    output = []
    for position, row in enumerate(rows):
        if len(row)>len(headers):
            raise Problem(422, "invalid_row", "Число значений превышает число заголовков.")
        if not any(v is not None and str(v).strip() for v in row):
            continue
        if position >= MAX_ROWS:
            raise Problem(422, "too_many_rows", "Максимум 1000 строк данных.")
        # Preserve internal gaps without counting trailing blank lines.
        output.extend({} for _ in range(position - len(output)))
        output.append(dict(zip(headers, row)))
    if not output:
        raise Problem(422, "empty_import", "В файле нет строк данных.")
    return output


def parse_text(content, source):
    if len(content.encode("utf-8"))>MAX_BYTES:
        raise Problem(413, "import_too_large", "Максимальный размер импорта — 2 МБ.")
    try:
        content = content.removeprefix("\ufeff")
        if source == "json":
            parsed = json.loads(content, object_pairs_hook=unique_object, parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
            # Own JSON exports can be imported back without losing feature names.
            if isinstance(parsed, dict) and "analysis" in parsed:
                parsed = parsed["analysis"]["snapshot"]["input"]["values"]
            elif isinstance(parsed, dict) and "snapshot" in parsed:
                parsed = parsed["snapshot"]["input"]["values"]
            elif isinstance(parsed, dict) and "input" in parsed:
                parsed = parsed["input"]["values"]
            rows = parsed if isinstance(parsed, list) else [parsed]
            if not rows or len(rows)>MAX_ROWS or any(not isinstance(r, dict) or len(r)>MAX_COLUMNS for r in rows):
                raise ValueError()
            return [{k: v for k, v in row.items() if not k.startswith("_")} for row in rows]
        # Decimal commas in values are not evidence of a CSV delimiter.
        lines = [line for line in content.splitlines() if line.strip()]
        if lines and all(":" in line for line in lines):
            pairs = [line.split(":", 1) for line in lines]
            if all(key.strip() and not any(c in key for c in ";\t") for key, _ in pairs):
                if len(pairs) > MAX_COLUMNS:
                    raise ValueError()
                return [unique_object([(k.strip(), v.strip()) for k, v in pairs])]
        # Only the header determines the separator. A lone column can contain
        # unquoted comma decimals; quoted CSV fields may contain delimiters.
        # Ignore separators inside quoted labels, including doubled quotes.
        # A trial parse with the wrong delimiter would treat the quote
        # following the real separator as part of the unquoted field.
        header = "".join(io.StringIO(content).readline().split('"')[::2])
        delimiter = next((sep for sep in ("\t", ";", ",") if sep in header), ";")
        reader = csv.reader(io.StringIO(content), delimiter=delimiter, strict=True)
        return table(next(reader), reader)
    except (ValueError, KeyError, TypeError, StopIteration, csv.Error, RecursionError):
        raise Problem(422, "invalid_import", "Нужен JSON объект/массив, CSV с заголовками или строки «название: значение». Повторяющиеся ключи запрещены.")


def parse_file(filename, content):
    extension = filename.lower().rsplit(".", 1)[-1]
    if extension in ("csv", "json", "txt"):
        try:
            if content.startswith((b"\xff\xfe", b"\xfe\xff")):
                text = content.decode("utf-16")
            else:
                try:
                    text = content.decode("utf-8-sig")
                except UnicodeDecodeError:
                    text = content.decode("cp1251")
        except UnicodeDecodeError:
            raise Problem(422, "invalid_encoding", "Не удалось прочитать кодировку. Сохраните файл в UTF-8, UTF-16 с BOM или Windows-1251.")
        if "\x00" in text:
            raise Problem(422, "invalid_encoding", "Нужен текстовый файл без двоичных данных.")
        return {"Данные": parse_text(text, "json" if extension=="json" else "text")}
    if extension != "xlsx":
        raise Problem(422, "unsupported_file", "Поддерживаются CSV, JSON, TXT и XLSX.")
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            if len(archive.infolist())>20000 or sum(i.file_size for i in archive.infolist())>20_000_000:
                raise Problem(413, "expanded_file_too_large", "Распакованный XLSX превышает 20 МБ.")
        book = load_workbook(io.BytesIO(content), read_only=True, data_only=False, keep_links=False)
        try:
            if len(book.sheetnames)>20:
                raise Problem(422, "too_many_sheets", "Максимум 20 листов.")
            sheets = {}
            for sheet in book:
                if sheet.max_row and sheet.max_row>MAX_ROWS+1 or sheet.max_column and sheet.max_column>MAX_COLUMNS:
                    raise Problem(422, "spreadsheet_too_large", "Максимум 1000 строк и 1500 столбцов на лист.")
                rows = sheet.iter_rows(values_only=True)
                headers = next(rows, ())
                if not headers:
                    continue
                # Formulas are never evaluated; cells stay visible as preview issues.
                def convert():
                    for row in rows:
                        yield [v.isoformat() if isinstance(v, (date, datetime)) else v for v in row]
                try:
                    sheets[sheet.title] = table(headers, convert())
                except Problem as exc:
                    if exc.code != "empty_import":
                        raise
                    # Header-only sheets are common in spreadsheet templates.
                    continue
            if not sheets:
                raise Problem(422, "empty_import", "В книге нет данных.")
            return sheets
        finally:
            book.close()
    except Problem:
        raise
    except Exception:
        raise Problem(422, "invalid_xlsx", "Не удалось прочитать XLSX. Проверьте формат файла.")


def preview(rows, index, cohort, contract_hash, artifacts, mapping=None):
    if index>=len(rows):
        raise Problem(422, "row_out_of_range", "Выбранная строка отсутствует.")
    if not rows[index]:
        raise Problem(422, "empty_row", f"Строка данных № {index + 1} пуста. Выберите другую строку.")
    s = schema(cohort, artifacts)
    known = {f["name"] for f in s["features"]}
    source = rows[index]
    mapping = mapping or {}
    if any(k not in source or v not in known for k, v in mapping.items()):
        raise Problem(422, "invalid_mapping", "Проверьте сопоставление столбцов со схемой.")
    values, extra, issues = {}, [], []
    for name, value in source.items():
        target = mapping.get(name, name)
        if target not in known:
            extra.append(name); continue
        if target in values:
            issues.append(issue("mapping_conflict", target, "Два столбца указывают на один признак.")); continue
        if isinstance(value, (bool, list, dict)) or isinstance(value, str) and value.startswith("="):
            issues.append(issue("invalid_cell", target, "Формулы, логические значения и вложенные структуры не поддерживаются.")); continue
        values[target] = value
    validation = normalize(Input(cohort=cohort, case_id="IMPORT", contract_hash=contract_hash, values=values), artifacts)
    issues.extend(validation["issues"])
    if extra:
        issues.append(issue("unrecognized_columns", None, "Нераспознанные столбцы не будут применены. Можно сопоставить их вручную.", "warning"))
    return {"values": validation["normalized_input"]["values"], "record_count": len(rows), "selected_row": index,
            "recognized_columns": list(values), "unrecognized_columns": extra, "issues": issues}
