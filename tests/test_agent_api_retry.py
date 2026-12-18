import json
import sys
import tempfile
import unittest
from pathlib import Path


HARNESS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HARNESS / "lib"))

from agent_api_retry import classify_failure, cancellation_requested  # noqa: E402


class AgentApiRetryTest(unittest.TestCase):
    def test_gateway_key_validation_500_is_retryable(self):
        output = (
            '{"error_status":500,"error":"server_error",'
            '"result":"API Error: 500 Failed to validate API key"}'
        )
        self.assertEqual(classify_failure(1, output), "retry")

    def test_transport_timeout_is_retryable(self):
        self.assertEqual(
            classify_failure(1, "upstream request timed out"), "retry"
        )

    def test_authentication_401_is_not_retryable(self):
        self.assertEqual(
            classify_failure(1, "HTTP 401 invalid authentication"),
            "fail",
        )

    def test_bad_request_400_is_not_retryable(self):
        self.assertEqual(
            classify_failure(1, "HTTP 400 malformed request"), "fail"
        )

    def test_success_is_not_a_retry(self):
        self.assertEqual(classify_failure(0, ""), "success")


    def test_zero_exit_terminal_api_errors_are_not_success(self):
        for status in (500, 502, 503, 504, 429):
            with self.subTest(status=status):
                result = {"type": "result", "subtype": "success", "is_error": True,
                          "terminal_reason": "api_error", "api_error_status": status,
                          "result": "Earlier request mentioned 401"}
                self.assertEqual(classify_failure(0, json.dumps(result)), "retry")

    def test_zero_exit_permanent_and_unknown_terminal_errors_fail(self):
        for fields in ({"api_error_status": 401}, {"api_error_status": 400},
                       {"result": "unrecognized failure"}):
            with self.subTest(fields=fields):
                result = {"type": "result", "subtype": "success", "is_error": True, **fields}
                self.assertEqual(classify_failure(0, json.dumps(result)), "fail")

    def test_final_success_ignores_historical_api_errors(self):
        events = [{"type": "result", "is_error": True, "api_error_status": 503},
                  {"type": "result", "subtype": "success", "is_error": False,
                   "result": "Diagnosed API Error 503 and HTTP 401; completed."}]
        self.assertEqual(classify_failure(0, "\n".join(map(json.dumps, events))), "success")

    def test_final_error_does_not_scan_earlier_unrelated_statuses(self):
        output = json.dumps({"type": "assistant", "message": "HTTP 401"}) + "\n"
        output += json.dumps({"type": "result", "is_error": True,
                              "terminal_reason": "api_error", "api_error_status": 503})
        self.assertEqual(classify_failure(1, output), "retry")

    def test_terminal_reason_alone_marks_api_failure(self):
        output = json.dumps({"type": "result", "terminal_reason": "api_error",
                             "api_error_status": 503})
        self.assertEqual(classify_failure(0, output), "retry")

    def test_error_subtype_is_not_success_even_with_zero_exit(self):
        self.assertEqual(classify_failure(0, json.dumps(
            {"type": "result", "subtype": "error_during_execution",
             "errors": ["upstream connection reset"]})), "retry")

    def test_successful_result_does_not_hide_nonzero_process_exit(self):
        self.assertEqual(classify_failure(1, json.dumps(
            {"type": "result", "subtype": "success", "result": "Discussed 503"})), "fail")

    def test_operator_cancellation_marker_stops_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "operator_intervention.md"
            marker.write_text("# Operator cancellation\n", encoding="utf-8")
            self.assertTrue(cancellation_requested(marker))


if __name__ == "__main__":
    unittest.main()
