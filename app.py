import json
import threading
import time
from collections import deque

import paho.mqtt.client as mqtt
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="Aerospace Illumination Monitor",
    page_icon="💡",
    layout="wide",
)

MQTT_BROKER = "broker.hivemq.com"
MQTT_PORT = 1883
MQTT_TOPIC = "aero-mission-x/dsu/illumination/lux"

MODES = [
    "Lab / test bench",
    "Cabin: boarding / taxi",
    "Cabin: night cruise",
]


class MQTTLuxListener:
    def __init__(self, broker: str, port: int, topic: str):
        self.broker = broker
        self.port = port
        self.topic = topic
        self.lock = threading.Lock()
        self.latest_lux = None
        self.last_update = None
        self.connected = False
        self.listening = True
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        self._thread = None

    def _ensure_attrs(self):
        if not hasattr(self, "lock"):
            self.lock = threading.Lock()
        if not hasattr(self, "listening"):
            self.listening = True

    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        self._ensure_attrs()
        with self.lock:
            self.connected = (reason_code == 0)
            should_sub = self.listening
        if reason_code == 0 and should_sub:
            client.subscribe(self.topic)

    def _on_disconnect(self, client, userdata, disconnect_flags, reason_code, properties=None):
        self._ensure_attrs()
        with self.lock:
            self.connected = False

    def _on_message(self, client, userdata, msg):
        self._ensure_attrs()
        with self.lock:
            if not self.listening:
                return
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
            if "lux" in payload:
                val = float(payload["lux"])
                with self.lock:
                    self.latest_lux = val
                    self.last_update = time.time()
        except Exception:
            pass

    def set_listening(self, enabled: bool):
        self._ensure_attrs()
        with self.lock:
            self.listening = enabled
            is_conn = self.connected
        if is_conn:
            try:
                if enabled:
                    self.client.subscribe(self.topic)
                else:
                    self.client.unsubscribe(self.topic)
            except Exception:
                pass

    def start(self):
        self._ensure_attrs()
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            self.client.connect(self.broker, self.port, keepalive=60)
            self.client.loop_forever()
        except Exception:
            with self.lock:
                self.connected = False

    def snapshot(self):
        self._ensure_attrs()
        with self.lock:
            return self.latest_lux, self.last_update, self.connected, self.listening


@st.cache_resource
def get_listener() -> MQTTLuxListener:
    listener = MQTTLuxListener(MQTT_BROKER, MQTT_PORT, MQTT_TOPIC)
    listener.start()
    return listener


def read_listener_state(listener, listening_pref: bool):
    """Safely handles both new (4-tuple) and legacy cached (3-tuple) listener instances."""
    if not hasattr(listener, "set_listening"):
        get_listener.clear()
        listener = get_listener()

    listener.set_listening(listening_pref)
    snap = listener.snapshot()
    if len(snap) == 4:
        return snap
    latest_lux, last_update, connected = snap
    return latest_lux, last_update, connected, listening_pref


def is_below_threshold(lux: float, mode: str) -> tuple[bool, str]:
    """Checks whether lux is below the normal lower threshold for the selected mode."""
    if mode == "Lab / test bench":
        if lux < 300.0:
            return True, f"Below 300 lux emergency floor ({lux:.1f} lux < 300 lux)"
        if lux < 500.0:
            return True, f"Below 500 lux normal lower threshold ({lux:.1f} lux < 500 lux)"
        return False, ""

    if mode == "Cabin: boarding / taxi":
        if lux < 150.0:
            return True, f"Below 150 lux emergency floor ({lux:.1f} lux < 150 lux)"
        if lux < 300.0:
            return True, f"Below 300 lux normal lower threshold ({lux:.1f} lux < 300 lux)"
        return False, ""

    return False, ""


def sync_constant_alert_tune(active: bool, urgent: bool):
    """Starts or stops a repeating Web Audio alert tune while below threshold."""
    active_js = "true" if active else "false"
    freq = 880.0 if urgent else 659.25
    interval_ms = 350 if urgent else 550
    note_dur = 0.24 if urgent else 0.35

    components.html(
        f"""
        <script>
        (function() {{
            const shouldPlay = {active_js};
            const freq = {freq};
            const intervalMs = {interval_ms};
            const noteDur = {note_dur};

            function stopTune() {{
                if (window.__aeroAlertTimer) {{
                    clearInterval(window.__aeroAlertTimer);
                    window.__aeroAlertTimer = null;
                }}
                window.__aeroAlertSignature = null;
            }}

            function playTone() {{
                try {{
                    const AudioCtx = window.AudioContext || window.webkitAudioContext;
                    if (!window.__aeroAudioCtx) {{
                        window.__aeroAudioCtx = new AudioCtx();
                    }}
                    const ctx = window.__aeroAudioCtx;
                    if (ctx.state === "suspended") {{
                        ctx.resume();
                    }}
                    const osc = ctx.createOscillator();
                    const gain = ctx.createGain();
                    osc.type = "sawtooth";
                    osc.frequency.setValueAtTime(freq, ctx.currentTime);
                    gain.gain.setValueAtTime(0.12, ctx.currentTime);
                    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + noteDur);
                    osc.connect(gain);
                    gain.connect(ctx.destination);
                    osc.start();
                    osc.stop(ctx.currentTime + noteDur);
                }} catch (e) {{}}
            }}

            if (!shouldPlay) {{
                stopTune();
                return;
            }}

            const sig = freq + ":" + intervalMs;
            if (window.__aeroAlertSignature === sig && window.__aeroAlertTimer) {{
                return;
            }}

            stopTune();
            window.__aeroAlertSignature = sig;
            playTone();
            window.__aeroAlertTimer = setInterval(playTone, intervalMs);
        }})();
        </script>
        """,
        height=0,
        width=0,
    )


def classify_state(lux: float, mode: str) -> tuple[str, str]:
    """Returns (STATE, reason) aligned with aerospace lighting threshold bands."""
    if mode == "Lab / test bench":
        if 500.0 <= lux <= 1000.0:
            return "NORMAL", "Within 500–1000 lux task band (EN 12464-1 / CIBSE SLL Guide 1)"
        if (300.0 <= lux < 500.0) or (1000.0 < lux <= 1500.0):
            detail = "Too dim (< 500 lux)" if lux < 500.0 else "High illuminance (> 1000–1500 lux)"
            return "WARNING", detail
        return "EMERGENCY", "Outside lab limits (< 300 lux or > 1500 lux)"

    if mode == "Cabin: boarding / taxi":
        if 300.0 <= lux <= 500.0:
            return "NORMAL", "Within 300–500 lux boarding/taxi design band"
        if (150.0 <= lux < 300.0) or (500.0 < lux <= 700.0):
            detail = "Too dim (< 300 lux)" if lux < 300.0 else "Too bright (> 500–700 lux)"
            return "WARNING", detail
        return "EMERGENCY", "Outside boarding/taxi limits (< 150 lux or > 700 lux)"

    if 0.0 <= lux <= 50.0:
        return "NORMAL", "Within 0–50 lux night-cruise comfort band"
    if 50.0 < lux <= 100.0:
        return "WARNING", "Above 50 lux (may disturb sleep physiology)"
    return "EMERGENCY", "Exceeds 100 lux night-cruise ceiling"


def main():
    st.title("✈️ Aerospace Cabin & Lab Illumination Monitor")
    st.caption("Aligned with EN 12464-1, CIBSE SLL Guide 1, and cabin illumination bands")

    if "receiving_packets" not in st.session_state:
        st.session_state.receiving_packets = True

    listener = get_listener()
    mqtt_lux, last_ts, mqtt_ok, is_listening = read_listener_state(
        listener, st.session_state.receiving_packets
    )

    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns([2, 1, 1, 1])
    with ctrl_col1:
        mode = st.selectbox("Operating Mode", MODES, index=0)
    with ctrl_col2:
        live_mqtt = st.toggle("Live MQTT (Wokwi ESP32)", value=True)
    with ctrl_col3:
        sound_enabled = st.toggle("Enable Alert Sound", value=True)
    with ctrl_col4:
        if st.session_state.receiving_packets:
            if st.button("⏹ Stop Receiving", use_container_width=True):
                st.session_state.receiving_packets = False
                if hasattr(listener, "set_listening"):
                    listener.set_listening(False)
                st.rerun()
        else:
            if st.button("▶ Start Receiving", type="primary", use_container_width=True):
                st.session_state.receiving_packets = True
                if hasattr(listener, "set_listening"):
                    listener.set_listening(True)
                st.rerun()

    slider_label = (
        "Fallback / Test Lux (used when paused or no recent MQTT packet arrives)"
        if live_mqtt
        else "Manual Lux Input"
    )
    manual_lux = st.slider(slider_label, min_value=0.0, max_value=2000.0, value=600.0, step=1.0)

    fresh_mqtt = (
        live_mqtt
        and is_listening
        and (mqtt_lux is not None)
        and (last_ts is not None)
        and ((time.time() - last_ts) <= 10.0)
    )
    active_lux = float(mqtt_lux) if fresh_mqtt else float(manual_lux)

    if "history" not in st.session_state:
        st.session_state.history = deque(maxlen=120)
    if "last_recorded_ts" not in st.session_state:
        st.session_state.last_recorded_ts = None

    if fresh_mqtt:
        if last_ts != st.session_state.last_recorded_ts:
            st.session_state.history.append(active_lux)
            st.session_state.last_recorded_ts = last_ts
    elif not live_mqtt or not is_listening:
        st.session_state.history.append(active_lux)

    state, reason = classify_state(active_lux, mode)
    below_thresh, below_msg = is_below_threshold(active_lux, mode)
    urgent_low = below_thresh and (state == "EMERGENCY")

    sync_constant_alert_tune(active=(sound_enabled and below_thresh), urgent=urgent_low)

    if state == "NORMAL":
        st.success(f"🟢 **NORMAL** — {reason}")
    elif state == "WARNING":
        st.warning(f"🟡 **WARNING** — {reason}")
    else:
        st.error(f"🔴 **EMERGENCY** — {reason}")

    if below_thresh:
        st.caption(f"🔊 Constant low-lux alert active: {below_msg}")

    if not is_listening and live_mqtt:
        st.info("⏸ Packet reception is **STOPPED**. Click **Start Receiving** above to resume live Wokwi MQTT packets.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active Illuminance", f"{active_lux:.2f} lux")
    c2.metric("Active State", state)
    c3.metric("Operating Mode", mode)
    if not is_listening:
        link_status = "Paused (Stopped)"
    elif fresh_mqtt:
        link_status = "Connected (Live)"
    elif mqtt_ok:
        link_status = "Connected (Stale/Manual)"
    else:
        link_status = "Manual / Offline"
    c4.metric("MQTT Broker Link", link_status)

    st.divider()

    st.subheader("Mode Threshold Reference")
    st.table(
        {
            "Mode": MODES,
            "🟢 NORMAL": [
                "500–1000 lux",
                "300–500 lux",
                "0–50 lux",
            ],
            "🟡 WARNING": [
                "300–<500 or >1000–1500 lux",
                "150–<300 or >500–700 lux",
                ">50–100 lux",
            ],
            "🔴 EMERGENCY": [
                "<300 or >1500 lux",
                "<150 or >700 lux",
                ">100 lux",
            ],
        }
    )

    st.subheader("Recent Illuminance Trend")
    st.line_chart(list(st.session_state.history))

    if live_mqtt and is_listening:
        time.sleep(1.0)
        st.rerun()


if __name__ == "__main__":
    main()
