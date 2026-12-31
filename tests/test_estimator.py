"""Smoke test for FitScan silhouette segmentation and Ramanujan measurement math."""

from backend.estimator import estimate_measurements, generate_sample_pair


def test_sample_measurements_realistic():
    front, side = generate_sample_pair()
    res = estimate_measurements(front, side, height_cm=175.0, fit_preference="regular")
    m = res["measurements"]

    print(f"Backend: {res['backend']} | Latency: {res['processing_ms']} ms")
    print("Measurements (cm):", m)
    print("Recommendations:", res["recommendations"])

    assert 38.0 <= m["shoulder_cm"] <= 52.0, f"Unexpected shoulder: {m['shoulder_cm']}"
    assert 84.0 <= m["chest_cm"] <= 112.0, f"Unexpected chest: {m['chest_cm']}"
    assert 68.0 <= m["waist_cm"] <= 95.0, f"Unexpected waist: {m['waist_cm']}"
    assert 84.0 <= m["hip_cm"] <= 112.0, f"Unexpected hip: {m['hip_cm']}"
    assert 70.0 <= m["inseam_cm"] <= 88.0, f"Unexpected inseam: {m['inseam_cm']}"
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    test_sample_measurements_realistic()
