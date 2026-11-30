import copy
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("can_preflight", Path(__file__).with_name("can_preflight.py"))
can = importlib.util.module_from_spec(spec)
spec.loader.exec_module(can)


def interface(rx=100, tx=100):
    return {"sysfs_exists": True, "raw": {"returncode": 0}, "link": {
        "flags": ["UP", "LOWER_UP"], "operstate": "UNKNOWN",
        "linkinfo": {"info_kind": "can", "info_data": {
            "state": "ERROR-ACTIVE", "ctrlmode": ["FD"], "bittiming": {"bitrate": 1000000},
            "data_bittiming": {"bitrate": 5000000}, "berr_counter": {"rx": 0, "tx": 0}}},
        "stats64": {"rx": {"packets": rx, "errors": 0, "dropped": 0},
                    "tx": {"packets": tx, "errors": 0, "dropped": 0}}}}


class PassiveDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.before = {"can0": interface()}
        self.after = {"can0": interface(200, 200)}
        self.subscriptions = {"all": {"text": "", "error": None}}

    def assess(self, **kwargs):
        return can.classify(self.before, self.after, self.subscriptions, **kwargs)

    def codes(self):
        return {f["code"] for f in self.assess()["findings"]}

    def test_healthy_link_unknown_operstate_never_proves_motor_or_motion(self):
        result = self.assess()
        self.assertEqual(result["exit_code"], 0)
        self.assertFalse(result["motor_health_verified"])
        self.assertFalse(result["motion_authorized"])

    def test_idle_has_no_motor_health_evidence(self):
        self.after = copy.deepcopy(self.before)
        self.assertEqual(self.assess()["exit_code"], 2)
        self.assertIn("NO_RX_EVIDENCE", self.codes())

    def test_bus_off_and_transient_recovery(self):
        self.after["can0"]["link"]["linkinfo"]["info_data"]["state"] = "BUS-OFF"
        self.assertEqual(self.assess()["exit_code"], 1)
        self.before, self.after = self.after, self.before
        self.assertIn("EARLIER_CAN_FAULT", self.codes())

    def test_missing_interface_not_permission_error(self):
        self.after["can0"] = {"sysfs_exists": False, "link": None}
        self.assertIn("INTERFACE_MISSING", self.codes())
        self.after["can0"] = {"sysfs_exists": True, "link": None}
        self.assertEqual(self.assess()["exit_code"], 2)
        self.assertIn("LINK_UNOBSERVABLE", self.codes())

    def test_classic_can_and_wrong_data_rate(self):
        data = self.after["can0"]["link"]["linkinfo"]["info_data"]
        data["ctrlmode"] = []
        data["data_bittiming"]["bitrate"] = 1000000
        self.assertTrue({"FD_DISABLED", "DATA_BITRATE_MISMATCH"} <= self.codes())

    def test_historical_errors_vs_new_errors(self):
        for snapshot in (self.before, self.after):
            snapshot["can0"]["link"]["stats64"]["rx"]["errors"] = 12
        self.assertEqual(self.assess()["exit_code"], 0)
        self.after["can0"]["link"]["stats64"]["rx"]["errors"] = 13
        self.assertIn("ERROR_COUNTER_INCREASE", self.codes())

    def test_bus_error_counter_and_reset(self):
        self.after["can0"]["link"]["linkinfo"]["info_data"]["berr_counter"]["tx"] = 8
        self.assertIn("BUS_ERROR_COUNTER_INCREASE", self.codes())
        self.after = {"can0": interface(1, 1)}
        self.assertIn("COUNTER_RESET", self.codes())
        self.assertEqual(self.assess()["exit_code"], 2)

    def test_existing_subscriber_is_not_automatically_competing_writer(self):
        self.subscriptions["all"]["text"] = "can0 000 000 000 000 10 raw\n"
        self.assertEqual(self.assess()["exit_code"], 0)
        self.assertEqual(self.assess(expect_idle=True)["exit_code"], 1)

    def test_unknown_fd_and_statistics(self):
        del self.after["can0"]["link"]["linkinfo"]["info_data"]["ctrlmode"]
        del self.after["can0"]["link"]["stats64"]
        self.assertEqual(self.assess()["exit_code"], 2)

    def test_vcan_not_physical_interface(self):
        self.after["can0"]["link"]["linkinfo"]["info_kind"] = "vcan"
        self.assertIn("NOT_PHYSICAL_CAN", self.codes())

    def test_collector_uses_only_observation_commands(self):
        calls = []
        def record(argv, timeout=6):
            calls.append(argv)
            return {"argv": argv, "returncode": 0, "stdout": "", "stderr": ""}
        with patch.object(can, "snapshot", side_effect=[self.before, self.after]), \
             patch.object(can, "run", side_effect=record), \
             patch.object(can, "read_text", return_value={"text": "", "error": None}), \
             patch.object(can.time, "sleep"):
            can.collect(["can0"], 0.1, container="laiting-openarm-gateway")
        for argv in calls:
            if argv[:2] == ["docker", "exec"]:
                self.assertEqual(argv[3:6], ["openarm-test", "ros2", "control"])
                self.assertIn(argv[6], ["list_controllers", "list_hardware_components", "list_hardware_interfaces"])
            else:
                self.assertIn(argv[0], ["ps", "dmesg", "docker"])
                if argv[0] == "docker":
                    self.assertIn(argv[1], ["ps", "inspect", "logs"])


if __name__ == "__main__":
    unittest.main()
