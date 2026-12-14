from triagemate.domain.taxonomy import CATEGORIES, normalize_label, to_current


def test_nine_current_codes():
    assert CATEGORIES == ("DRIVE_MOTOR", "SENSOR_SAFETY", "CONTROL_UNIT", "POWER_SUPPLY",
                          "MECHANICAL_TRACK", "ACCESS_READER", "LOCKING",
                          "INSTALLATION_ADJUST", "OTHER")

def test_normalize_spelling_variants():
    for raw in ("Sensor Safety", "sensor_safety", "SENSOR-SAFETY", "SENSOR_SAFETY "):
        assert normalize_label(raw) == "SENSOR_SAFETY"

def test_old_codes_map_one_to_one():
    assert to_current("MOTOR") == "DRIVE_MOTOR"
    assert to_current("misc") == "OTHER"
    assert to_current("Drive Motor") == "DRIVE_MOTOR"

def test_unmappable_labels_return_none():
    for raw in ("ELECTRONICS", "", "   ", "BANANA"):
        assert to_current(raw) is None
