"""Append one completed evaluation with visible feature explanations. No Drive access required."""
import json
import re
from datetime import datetime, timedelta, timezone
from urllib.parse import quote
from uuid import uuid4

import streamlit as st

SCENARIOS = "Сценарии"
UVP = "UVP"
STAMP = "Дата и время (МСК)"
RUN = "ID анализа"
HEADERS = {
    SCENARIOS: [
        STAMP, "Сценарий", "ID сценария", "Длительность, с", "Сцен", "Основной посыл",
        "MD", "Класс MD", "P низкий", "P средний", "P высокий",
        "Главный персонаж", "Числовое предложение", "Количество выгод",
        "Необходимость объяснения новизны", "Промо", "Точность содержания",
        "Конкуренция посылов", "Показ ключевой функции сервиса/продукта",
        "Время раскрытия роли продукта", "Оценщиков", RUN, "Хеш сценария",
        "Модель", "Классификатор", "Протокол",
    ],
    UVP: [
        STAMP, "Ролик", "Вертикаль", "Длительность, с",
        *(f"{label} №{i}" for i in range(1, 6) for label in ("Имидж", "UVP", "Балл")),
        *(f"Детализация имиджа №{i}" for i in range(1, 6)),
        "Разница 1–2", "Уникальных UVP", "Лидеров", RUN, "Хеш видео", "Версия модели",
    ],
}


FEATURES = HEADERS[SCENARIOS][11:20]
HEADERS[SCENARIOS][20:20] = ["Обоснование — " + label for label in FEATURES]


def explanation(score, text):
    value = f"{score:.2f}".rstrip("0").rstrip(".").replace(".", ",")
    impact, _, details = text.partition("\n")
    return {**cell(f"Оценка {value}   |   {impact}\n\n{details}".rstrip()),
            "userEnteredFormat": {"wrapStrategy": "WRAP", "verticalAlignment": "TOP",
                                  "horizontalAlignment": "LEFT", "textFormat": {"fontSize": 10}}}


def column_name(index):
    name = ""
    while index >= 0:
        index, letter = divmod(index, 26)
        name = chr(65 + letter) + name
        index -= 1
    return name


def cell(value, note=""):
    if value is None:
        return {}
    # Explicit stringValue keeps filenames, quotes and model output literal.
    data = {"stringValue": value} if isinstance(value, str) else {"numberValue": float(value)}
    return {"userEnteredValue": data, **({"note": note} if note else {})}


def connect(config):
    from google.auth.transport.requests import AuthorizedSession
    from google.oauth2.service_account import Credentials
    info = json.loads(config["credentials_json"])
    if info["token_uri"] != "https://oauth2.googleapis.com/token":
        raise ValueError("Invalid token endpoint")
    credentials = Credentials.from_service_account_info(
        info, scopes=["https://www.googleapis.com/auth/spreadsheets"])
    return AuthorizedSession(credentials)


def header_requests(title, sheet_id):
    values = []
    for label in HEADERS[title]:
        values.append({**cell(label), "userEnteredFormat": {
            "backgroundColor": {"red": .10, "green": .23, "blue": .35},
            "textFormat": {"bold": True, "foregroundColor": {"red": 1, "green": 1, "blue": 1}},
            "wrapStrategy": "WRAP"}})
    requests = [
        {"updateSheetProperties": {"properties": {"sheetId": sheet_id,
            "gridProperties": {"frozenRowCount": 1, "frozenColumnCount": 2}},
            "fields": "gridProperties.frozenRowCount,gridProperties.frozenColumnCount"}},
        {"updateDimensionProperties": {"range": {"sheetId": sheet_id, "dimension": "COLUMNS",
            "startIndex": 0, "endIndex": len(values)}, "properties": {"pixelSize": 168},
            "fields": "pixelSize"}},
        {"updateCells": {"start": {"sheetId": sheet_id, "rowIndex": 0, "columnIndex": 0},
            "rows": [{"values": values}], "fields": "userEnteredValue,userEnteredFormat"}},
    ]


    start, end, size = (20, 29, 390) if title == SCENARIOS else (19, 24, 430)
    requests.append({"updateDimensionProperties": {"range": {"sheetId": sheet_id,
        "dimension": "COLUMNS", "startIndex": start, "endIndex": end},
        "properties": {"pixelSize": size}, "fields": "pixelSize"}})
    return requests


def append(session, book, title, values, retry=False):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", book) or len(values) != len(HEADERS[title]):
        raise ValueError("Invalid spreadsheet or row")
    url = "https://sheets.googleapis.com/v4/spreadsheets/" + book

    def get(path="", **params):
        response = session.get(url + path, params=params, timeout=(5, 15))
        response.raise_for_status()
        return response.json()

    def read(tab, area=""):
        name = "'" + tab.replace("'", "''") + "'" + area
        return get("/values/" + quote(name, safe=""), valueRenderOption="FORMULA").get("values", [])

    sheets = get(fields="sheets(properties(sheetId,title,gridProperties(columnCount)))")["sheets"]
    tabs = {s["properties"]["title"]: s["properties"]["sheetId"] for s in sheets}
    widths = {s["properties"]["sheetId"]: s["properties"].get("gridProperties", {}).get(
        "columnCount", 26) for s in sheets}

    def initialize(tab):
        missing = len(HEADERS[tab]) - widths.get(tabs[tab], len(HEADERS[tab]))
        if missing > 0:
            requests.append({"appendDimension": {"sheetId": tabs[tab], "dimension": "COLUMNS",
                                                 "length": missing}})
        requests.extend(header_requests(tab, tabs[tab]))

    requests = []
    existing = title in tabs
    if len(tabs) == 1 and next(iter(tabs)) in ("Sheet1", "Лист1", "Лист 1"):
        old = next(iter(tabs))
        if not read(old):
            tabs[title] = tabs.pop(old)
            requests.append({"updateSheetProperties": {"properties": {
                "sheetId": tabs[title], "title": title}, "fields": "title"}})
            initialize(title)
    if title not in tabs:
        tabs[title] = max(tabs.values(), default=0) + 1
        requests.append({"addSheet": {"properties": {"title": title, "sheetId": tabs[title],
            "gridProperties": {"columnCount": max(26, len(HEADERS[title])), "rowCount": 1000}}}})
        initialize(title)
    if existing:
        header = read(title, "!1:1")
        if not header and not read(title):
            initialize(title)
        elif header != [HEADERS[title]]:
            raise ValueError("Unexpected columns")
        elif retry:
            index = HEADERS[title].index(RUN)
            col = column_name(index)
            if [values[index]["userEnteredValue"]["stringValue"]] in read(title, f"!{col}:{col}"):
                return
    # Header setup and append, including notes, succeed or fail together.
    requests.append({"appendCells": {"sheetId": tabs[title], "rows": [{"values": values}],
                                    "fields": "userEnteredValue,note,userEnteredFormat"}})
    response = session.post(url + ":batchUpdate", json={"requests": requests}, timeout=(5, 20))
    response.raise_for_status()


def _send(run, retry):
    pending = st.session_state["sheets_pending"]
    title, name, stamp, build, args = pending[run]
    try:
        row = build(*args)
        row[STAMP] = cell(stamp)
        row[RUN] = cell(run)
        values = [row[key] for key in HEADERS[title]]
        config = st.secrets["gsheets"]
        with connect(config) as session:
            append(session, config["spreadsheet_id"].strip(), title, values, retry)
    except Exception as exc:
        # Never render an exception that could contain credentials or source data.
        code = getattr(getattr(exc, "response", None), "status_code", None)
        reason = {403: "Проверьте доступ редактора и Google Sheets API.",
                  404: "Проверьте ID таблицы и доступ.",
                  429: "Достигнут лимит запросов. Повторите через минуту."}.get(
                      code, "Проверьте подключение, Secrets и заголовки таблицы.")
        st.warning(f"Запись в Google Sheets не подтверждена. {reason}")
        return
    del pending[run]
    st.session_state["sheets_saved"] = st.session_state.get("sheets_saved", 0) + 1


def save(title, name, build, *args):
    run = str(uuid4())
    stamp = datetime.now(timezone(timedelta(hours=3))).strftime("%Y-%m-%d %H:%M:%S")
    st.session_state.setdefault("sheets_pending", {})[run] = (title, name, stamp, build, args)
    _send(run, False)


def history_url():
    """Use the same destination as append(), without exposing credentials."""
    try:
        book = st.secrets["gsheets"]["spreadsheet_id"]
    except (FileNotFoundError, KeyError, TypeError):
        return None
    if isinstance(book, str) and re.fullmatch(r"[a-zA-Z0-9_-]+", book.strip()):
        return f"https://docs.google.com/spreadsheets/d/{book.strip()}/edit"
    return None


def show_history():
    url = history_url()
    if url:
        st.markdown(f"[Все сохранённые результаты в Google Таблицах]({url})")


def retries():
    for run, (_, name, *_) in list(st.session_state.get("sheets_pending", {}).items()):
        if st.button(f"Повторить запись в таблицу · {name}", key="retry_" + run):
            _send(run, True)
    count = st.session_state.pop("sheets_saved", 0)
    if count:
        url = history_url()
        link = f" [Открыть таблицу]({url})" if url else ""
        st.success(f"Сохранено в Google Sheets: {count}.{link}")
