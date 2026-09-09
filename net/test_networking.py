"""
Automated Test Suite for Phase 4: Networking & Distributed Systems
Validates MQTT routing, RF impairment simulation, store-and-forward persistence, and WebSocket broadcasting.
"""

import sys
import time
import json
import threading

# Ensure project root is in sys.path
sys.path.insert(0, "D:/wildfire-detection")

from net.mqtt_client import MQTTBrokerRouter, MQTTMessage, UAVMQTTClient
from net.network_channel import NetworkChannelSimulator
from net.store_and_forward import StoreAndForwardBuffer
from net.websocket_gateway import WebSocketGateway


def test_mqtt_pub_sub_and_routing():
    print("\n--- TEST 1: MQTT Pub/Sub & Wildcard Topic Routing ---")
    broker = MQTTBrokerRouter()
    
    received_telemetry = []
    received_commands = []

    # Wildcard subscriber for fleet telemetry
    broker.subscribe("uav/+/telemetry", lambda msg: received_telemetry.append(json.loads(msg.payload)))
    
    # Specific subscriber for UAV-01 commands
    uav1 = UAVMQTTClient(uav_id="UAV-01", broker=broker)
    uav1.command_callback = lambda cmd: received_commands.append(cmd)

    uav2 = UAVMQTTClient(uav_id="UAV-02", broker=broker)

    # Publish telemetry from both UAVs
    uav1.publish_telemetry({"uav_id": "UAV-01", "lat": 37.77, "lon": -122.41, "alt": 100.0})
    uav2.publish_telemetry({"uav_id": "UAV-02", "lat": 37.78, "lon": -122.42, "alt": 120.0})

    # Publish GCS command to UAV-01
    broker.publish(MQTTMessage("uav/UAV-01/command", {"action": "INSPECT", "target_lat": 37.775, "target_lon": -122.415}))

    assert len(received_telemetry) == 2, f"Expected 2 telemetry packets, got {len(received_telemetry)}"
    assert len(received_commands) == 1, f"Expected 1 command for UAV-01, got {len(received_commands)}"
    assert received_commands[0]["action"] == "INSPECT"
    print(f"  Received Telemetry Packets: {len(received_telemetry)} | Commands Dispatched: {len(received_commands)}")
    print("  [PASS] Test 1: MQTT Pub/Sub & Routing Passed!")


def test_rf_channel_impairments():
    print("\n--- TEST 2: Tactical RF Channel Impairments (Latency & Drops) ---")
    channel = NetworkChannelSimulator(mean_latency_ms=40.0, latency_jitter_ms=10.0, packet_loss_rate=0.10)
    
    delivered = []
    total_packets = 100

    for i in range(total_packets):
        msg = MQTTMessage(f"test/packet/{i}", {"seq": i})
        channel.transmit(msg, lambda m: delivered.append(m))

    # Wait for transmissions to arrive
    time.sleep(0.35)

    drop_count = total_packets - len(delivered)
    measured_loss_rate = drop_count / total_packets
    print(f"  Transmitted: {total_packets} | Delivered: {len(delivered)} | Dropped: {drop_count} (Measured Loss: {measured_loss_rate:.1%})")
    
    assert len(delivered) > 75, "Too many packets lost"
    assert drop_count > 0, "Packet drop simulation should have dropped at least 1 packet with 10% drop rate"
    print("  [PASS] Test 2: RF Channel Impairment Simulation Passed!")


def test_store_and_forward_blackout():
    print("\n--- TEST 3: Store-and-Forward Zero Data Loss across Total Blackout ---")
    buffer = StoreAndForwardBuffer(max_capacity=100)
    
    # 1. Simulate 100% signal blackout: Buffer 15 critical wildfire events
    for i in range(15):
        event = {"event_id": f"EVT-{i:03d}", "state": "CONFIRMED_FIRE", "fire_lat": 37.77 + i * 0.001}
        buffer.push(event, priority=2)

    assert buffer.pending_count == 15
    print(f"  During Blackout: {buffer.pending_count} critical events securely stored in onboard buffer.")

    # 2. Connection Restored: Flush and acknowledge batch
    unacked = buffer.peek_unacknowledged(batch_size=20)
    assert len(unacked) == 15
    highest_seq = unacked[-1]["seq_id"]

    # Ground station sends ACK
    buffer.acknowledge(up_to_seq_id=highest_seq)
    assert buffer.pending_count == 0
    print(f"  Link Restored: 15 events flushed to GCS and acknowledged (Pending: {buffer.pending_count}).")
    print("  [PASS] Test 3: Store-and-Forward Zero Data Loss Passed!")


def test_websocket_gateway_broadcast():
    print("\n--- TEST 4: WebSocket Gateway Multi-Client Broadcast ---")
    broker = MQTTBrokerRouter()
    gateway = WebSocketGateway(broker=broker)

    client1_msgs = []
    client2_msgs = []
    client3_msgs = []

    gateway.register_client(lambda msg: client1_msgs.append(msg))
    gateway.register_client(lambda msg: client2_msgs.append(msg))
    gateway.register_client(lambda msg: client3_msgs.append(msg))

    # Publish UAV alert
    uav1 = UAVMQTTClient(uav_id="UAV-01", broker=broker)
    uav1.publish_alert({"alert_type": "HIGH_RISK_FIRE", "lat": 37.776, "lon": -122.417})

    assert len(client1_msgs) == 1
    assert len(client2_msgs) == 1
    assert len(client3_msgs) == 1
    assert client1_msgs[0]["type"] == "CRITICAL_ALERT"
    print(f"  WebSocket Gateway broadcasted to {len(gateway.active_listeners)} connected clients simultaneously.")
    print("  [PASS] Test 4: WebSocket Gateway Broadcast Passed!")


if __name__ == "__main__":
    print("=" * 70)
    print("PHASE 4: NETWORKING & DISTRIBUTED SYSTEM TEST SUITE")
    print("=" * 70)
    test_mqtt_pub_sub_and_routing()
    test_rf_channel_impairments()
    test_store_and_forward_blackout()
    test_websocket_gateway_broadcast()
    print("\n" + "=" * 70)
    print("ALL 4 NETWORKING TESTS PASSED SUCCESSFULLY (100%)")
    print("=" * 70)