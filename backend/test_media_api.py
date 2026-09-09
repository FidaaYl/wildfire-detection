import sys
sys.path.insert(0, "D:/wildfire-detection")
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)

# 1. Test Samples endpoint
res_samples = client.get("/api/media/samples")
assert res_samples.status_code == 200
samples = res_samples.json()
print(f"Samples Available: {len(samples)}")
for s in samples:
    print(f"  - {s['id']}: {s['name']} ({s['category']})")

# 2. Test Analyze Sample (Fire)
res_fire = client.post("/api/media/analyze-sample/sample_fire_1?confidence_threshold=0.25")
assert res_fire.status_code == 200
data_fire = res_fire.json()
print(f"\nSample Fire Analysis Result:")
print(f"  Latency: {data_fire['latency_ms']} ms")
print(f"  Threat State: {data_fire['threat_state']}")
print(f"  Plumes Count: {data_fire['plumes_count']}")
for p in data_fire['plumes']:
    print(f"    -> Track #{p['track_id']} | Class: {p['class_name']} | Conf: {p['ema_confidence']} | GPS: ({p['target_lat']:.5f}, {p['target_lon']:.5f})")

# 3. Test Analyze Sample (Smoke)
res_smoke = client.post("/api/media/analyze-sample/sample_smoke_1?confidence_threshold=0.20")
assert res_smoke.status_code == 200
data_smoke = res_smoke.json()
print(f"\nSample Smoke Analysis Result:")
print(f"  Latency: {data_smoke['latency_ms']} ms")
print(f"  Threat State: {data_smoke['threat_state']}")
print(f"  Plumes Count: {data_smoke['plumes_count']}")

print("\nALL MEDIA ANALYSIS ENDPOINTS VERIFIED SUCCESSFULLY!")