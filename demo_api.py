"""Call the API with regular-day and festival-style sample inputs."""
import json
import urllib.request

BASE = "http://127.0.0.1:8000"


def call(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        BASE + path, data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if payload is None else "POST",
    )
    with urllib.request.urlopen(request) as response:
        print(response.status, response.read().decode("utf-8"))


if __name__ == "__main__":
    call("/health")
    print("Regular-day sample:")
    call("/predict", {"occupancy": 62, "arrivals": 8, "visitors": 3, "departures": 12})
    print("Festival-style sample:")
    call("/predict", {"occupancy": 88, "arrivals": 24, "visitors": 35, "departures": 5})
