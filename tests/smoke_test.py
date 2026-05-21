"""Smoke tests run against a live API endpoint after deployment."""
import argparse
import sys

import requests


def test_predict(base_url: str) -> None:
    """POST /predict with dummy features; assert HTTP 200 and expected response shape."""
    payload = {"features": [0.1] * 10}
    response = requests.post(f"{base_url}/predict", json=payload, timeout=10)
    assert response.status_code == 200, (
        f"/predict returned {response.status_code}: {response.text}"
    )
    body = response.json()
    assert "prediction" in body, f"Missing 'prediction' in response: {body}"
    assert "probability" in body, f"Missing 'probability' in response: {body}"
    assert body["prediction"] in (0, 1), f"Unexpected prediction value: {body['prediction']}"
    assert 0.0 <= body["probability"] <= 1.0, (
        f"probability out of range: {body['probability']}"
    )
    print(f"  /predict  OK — prediction={body['prediction']} probability={body['probability']:.4f}")


def test_health(base_url: str) -> None:
    """GET /health; assert HTTP 200 and status=='ok'."""
    response = requests.get(f"{base_url}/health", timeout=10)
    assert response.status_code == 200, (
        f"/health returned {response.status_code}: {response.text}"
    )
    body = response.json()
    assert body.get("status") == "ok", (
        f"/health status is '{body.get('status')}', expected 'ok'. Full response: {body}"
    )
    print(f"  /health   OK — model_version={body.get('model_version')} uptime={body.get('uptime_seconds')}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke tests for the MLOps API")
    parser.add_argument("--endpoint", default="http://localhost:8000", help="Base URL of the API")
    args = parser.parse_args()

    base_url = args.endpoint.rstrip("/")
    print(f"Running smoke tests against {base_url}")

    failures = []
    for name, fn in [("predict", test_predict), ("health", test_health)]:
        try:
            fn(base_url)
        except AssertionError as exc:
            print(f"  FAIL [{name}]: {exc}")
            failures.append(name)
        except requests.RequestException as exc:
            print(f"  ERROR [{name}]: {exc}")
            failures.append(name)

    if failures:
        print(f"\nSmoke tests FAILED: {failures}")
        sys.exit(1)

    print("\nAll smoke tests passed.")


if __name__ == "__main__":
    main()
