import unittest
from unittest.mock import Mock, patch
from sheets_log import append, cell, SCENARIOS, UVP, HEADERS, RUN, STAMP


def response(payload):
    reply = Mock()
    reply.json.return_value = payload
    return reply


class SheetsTest(unittest.TestCase):
    def setUp(self):
        self.session = Mock()
        self.tabs = response({"sheets": [{"properties": {"sheetId": n, "title": title}}
                                         for n, title in enumerate(HEADERS)]})

    def test_blank_book_and_notes(self):
        self.session.get.side_effect = [
            response({"sheets": [{"properties": {"sheetId": 0, "title": "Лист1"}}]}),
            response({})]
        values = [cell("=123", "test")] * len(HEADERS[UVP])
        append(self.session, "abc", UVP, values)
        actions = self.session.post.call_args.kwargs["json"]["requests"]
        self.assertFalse(any("addSheet" in a for a in actions))
        self.assertEqual(actions[0]["updateSheetProperties"]["properties"]["title"], UVP)
        self.assertEqual(len([a for a in actions if "updateCells" in a]), 1)
        last = actions[-1]["appendCells"]
        self.assertEqual(last["sheetId"], 0)
        self.assertEqual(last["rows"][0]["values"][0],
                         {"userEnteredValue": {"stringValue": "=123"}, "note": "test"})

    def test_retry_after_lost_response(self):
        for title, headers in HEADERS.items():
            self.session.get.side_effect = [self.tabs, response({"values": [headers]}),
                                            response({"values": [[RUN], ["same-run"]]})]
            append(self.session, "abc", title, [cell("same-run")] * len(headers), retry=True)
            self.session.post.assert_not_called()

    def test_failed_write_can_be_retried_with_same_id(self):
        import sheets_log
        with patch.object(sheets_log, "st") as ui, patch.object(sheets_log, "connect"), \
                patch.object(sheets_log, "append", side_effect=[TimeoutError(), None]) as write:
            ui.session_state = {}
            ui.secrets = {"gsheets": {"spreadsheet_id": "abc"}}
            ui.button.return_value = True
            sheets_log.save(UVP, "example", lambda: dict.fromkeys(HEADERS[UVP], cell(1)))
            self.assertEqual(len(ui.session_state["sheets_pending"]), 1)
            sheets_log.retries()
            self.assertFalse(ui.session_state["sheets_pending"])
            first, second = write.call_args_list
            self.assertEqual(first.args[3], second.args[3])
            self.assertTrue(second.args[4])

    def test_incompatible_sheet_is_preserved(self):
        self.session.get.side_effect = [self.tabs, response({"values": [["old"]]})]
        with self.assertRaises(ValueError):
            append(self.session, "abc", SCENARIOS, [cell(1)] * len(HEADERS[SCENARIOS]))
        self.session.post.assert_not_called()

    def test_scenario_with_and_without_summary(self):
        import tempfile
        from test_pipeline import FakeClient
        from scenario_model.config import ROOT, NUSVR_FEATURES, LABELS, read_json
        from scenario_model.pipeline import evaluate_card
        from sheet_row import scenario_row
        with tempfile.TemporaryDirectory() as cache:
            result = evaluate_card(read_json(ROOT / "examples/scenario.json"), FakeClient(cache),
                                   use_function_demo=True, use_nusvr=True)
        row = scenario_row(result)
        self.assertEqual(set(row), set(HEADERS[SCENARIOS]) - {RUN, STAMP})
        for feature in NUSVR_FEATURES:
            self.assertNotIn("note", row[LABELS[feature]])
            detail = row["Обоснование — " + LABELS[feature]]
            self.assertIn("вклад", detail["userEnteredValue"]["stringValue"])
            self.assertEqual(detail["userEnteredFormat"]["wrapStrategy"], "WRAP")
        with patch("sheet_row.read_summary", return_value={"promo": {
                "conclusion": "Есть акция.", "quote": "Скидка"}}):
            self.assertIn("«Скидка»", scenario_row(result)["Обоснование — Промо"]["userEnteredValue"]["stringValue"])

    def test_expanded_scenario_layout(self):
        from sheets_log import column_name
        self.assertEqual(column_name(HEADERS[SCENARIOS].index(RUN)), "AE")
        self.assertEqual(column_name(len(HEADERS[SCENARIOS])-1), "AI")
        self.session.get.side_effect = [
            response({"sheets": [{"properties": {"sheetId": 0, "title": "Sheet1"}}]}),
            response({})]
        append(self.session, "abc", SCENARIOS, [cell("x")] * 35)
        actions = self.session.post.call_args.kwargs["json"]["requests"]
        self.assertEqual(next(x["appendDimension"]["length"] for x in actions if "appendDimension" in x), 9)
        self.assertIn("userEnteredFormat", actions[-1]["appendCells"]["fields"])

    def test_single_destination_never_creates_sibling(self):
        for title, headers in HEADERS.items():
            self.session.get.side_effect = [
                response({"sheets": [{"properties": {"sheetId": 42, "title": title}}]}),
                response({"values": [headers]})]
            append(self.session, "abc", title, [cell(1)] * len(headers))
            actions = self.session.post.call_args.kwargs["json"]["requests"]
            self.assertEqual(len(actions), 1)
            self.assertEqual(actions[0]["appendCells"]["sheetId"], 42)

    def test_unrelated_sheet_is_preserved(self):
        for title, headers in HEADERS.items():
            self.session.get.side_effect = [
                response({"sheets": [{"properties": {"sheetId": 0, "title": "Sheet1"}}]}),
                response({"values": [["data"]]})]
            append(self.session, "abc", title, [cell(1)] * len(headers))
            actions = self.session.post.call_args.kwargs["json"]["requests"]
            self.assertEqual([a["addSheet"]["properties"]["title"]
                              for a in actions if "addSheet" in a], [title])
            self.assertEqual(actions[-1]["appendCells"]["sheetId"], 1)

    def test_history_uses_configured_destination(self):
        import sheets_log
        with patch.object(sheets_log, "st") as ui:
            ui.secrets = {"gsheets": {"spreadsheet_id": " demo-id_2 ", "credentials_json": "private"}}
            ui.session_state = {"sheets_saved": 1}
            self.assertIsNotNone(sheets_log.history_url())
            sheets_log.retries()
            for output in (ui.success,):
                self.assertIn("(https://docs.google.com/spreadsheets/d/demo-id_2/edit)", output.call_args.args[0])
                self.assertNotIn("private", output.call_args.args[0])

    def test_history_hidden_if_missing_or_invalid(self):
        import sheets_log
        with patch.object(sheets_log, "st") as ui:
            for config in ({}, {"gsheets": {}}, {"gsheets": {"spreadsheet_id": "bad)/url"}}):
                ui.secrets = config
                self.assertIsNone(sheets_log.history_url())
            ui.markdown.assert_not_called()

    def test_history_on_app_start(self):
        from streamlit.testing.v1 import AppTest
        from pathlib import Path
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
        app.secrets["gsheets"] = {"spreadsheet_id": "example_123"}
        app.run(timeout=20)
        self.assertFalse(app.exception)
        self.assertTrue(any("https://docs.google.com/spreadsheets/d/example_123/edit" in x.value for x in app.markdown))
