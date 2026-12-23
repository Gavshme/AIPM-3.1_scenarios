from jsonschema.exceptions import ValidationError
from scenario_model.config import LABELS, NUSVR_FEATURES
from scenario_model.explanations import read_summary, final_comment, contribution_display
from scenario_model.pipeline import explain_score
from sheets_log import cell, explanation


def scenario_row(result):
    card = result["card"]
    score = result["scoring"]
    classification = score["classification"]
    probabilities = classification["probabilities"]
    row = {
        "Сценарий": cell(str(result["input_card"].get("name") or card["id"])),
        "ID сценария": cell(card["id"]), "Длительность, с": cell(card["duration_sec"]),
        "Сцен": cell(len(card["scenes"])), "Основной посыл": cell(result["claim"]["fixed_main_claim"]),
        "MD": cell(score["score"]), "Класс MD": cell(score["class"]),
        "Оценщиков": cell(len(result["assessors"])), "Хеш сценария": cell(result["card_hash"]),
        "Модель": cell(result["model_id"]), "Классификатор": cell(classification["model_id"]),
        "Протокол": cell(result["protocol_version"]),
    }
    for label, probability in probabilities.items():
        row["P " + label.lower()] = cell(probability)
    try:
        summary = read_summary(result)
    except (ValidationError, ValueError, TypeError, KeyError):
        summary = {}
    _, contributions = explain_score(result)
    for key in NUSVR_FEATURES:
        item = summary.get(key, {})
        reason = final_comment(result, key, item.get("conclusion", ""))
        direction, _, amount = contribution_display(contributions[key])
        lines = [direction + " " + amount]
        if reason:
            lines.append(reason)
        if item.get("quote"):
            lines.append("В сценарии: «" + item["quote"] + "»")
        value = score["feature_means"][key]
        row[LABELS[key]] = cell(value)
        row["Обоснование — " + LABELS[key]] = explanation(value, "\n".join(lines))
    return row
