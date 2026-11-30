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
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        self._thread = None

    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        with self.lock:
            self.connected = (reason_code == 0)
        if reason_code == 0:
            client.subscribe(self.topic)

    def _on_disconnect(self, client, userdata, disconnect_flags, reason_code, properties=None):
        with self.lock:
            self.connected = False

    def _on_message(self, client, userdata, msg):
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
            if "lux" in payload:
                val = float(payload["lux"])
                with self.lock:
                    self.latest_lux = val
                    self.last_update = time.time()
        except Exception:
            pass

    def start(self):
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
        with self.lock:
            return self.latest_lux, self.last_update, self.connected


@st.cache_resource
def get_listener() -> MQTTLuxListener:
    listener = MQTTLuxListener(MQTT_BROKER, MQTT_PORT, MQTT_TOPIC)
    listener.start()
    return listener


def sync_constant_alert_tune(active: bool, state: str, tick: int):
    """Plays and refreshes a repeating alert tone in any mode while state is WARNING or EMERGENCY."""
    active_js = "true" if active else "false"
    freq = 880.0 if state == "EMERGENCY" else 659.25
    interval_ms = 350 if state == "EMERGENCY" else 550
    note_dur = 0.22 if state == "EMERGENCY" else 0.30

    components.html(
        f"""
        <div data-tick="{tick}" style="display:none;"></div>
        <script>
        (function() {{
            const parentWin = window.parent || window;
            const shouldPlay = {active_js};
            const freq = {freq};
            const intervalMs = {interval_ms};
            const noteDur = {note_dur};

            function stopTune() {{
                if (parentWin.__aeroAlertTimer) {{
                    clearInterval(parentWin.__aeroAlertTimer);
                    parentWin.__aeroAlertTimer = null;
                }}
                parentWin.__aeroAlertActiveKey = null;
            }}

            function playTone() {{
                try {{
                    const AudioCtx = parentWin.AudioContext || parentWin.webkitAudioContext || window.AudioContext || window.webkitAudioContext;
                    if (!parentWin.__aeroAudioCtx) {{
                        parentWin.__aeroAudioCtx = new AudioCtx();
                    }}
                    const ctx = parentWin.__aeroAudioCtx;
                    if (ctx.state === "suspended") {{
                        ctx.resume();
                    }}
                    const osc = ctx.createOscillator();
                    const gain = ctx.createGain();
                    osc.type = "sawtooth";
                    osc.frequency.setValueAtTime(freq, ctx.currentTime);
                    gain.gain.setValueAtTime(0.14, ctx.currentTime);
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

            const key = freq + ":" + intervalMs;
            if (parentWin.__aeroAlertActiveKey === key && parentWin.__aeroAlertTimer) {{
                playTone();
                return;
            }}

            stopTune();
            parentWin.__aeroAlertActiveKey = key;
            playTone();
            parentWin.__aeroAlertTimer = setInterval(playTone, intervalMs);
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

    # Mode 3: Cabin: night cruise
    if 0.0 <= lux <= 50.0:
        return "NORMAL", "Within 0–50 lux night-cruise comfort band"
    if 50.0 < lux <= 100.0:
        return "WARNING", "Above 50 lux (may disturb sleep physiology)"
    return "EMERGENCY", "Exceeds 100 lux night-cruise ceiling"


def main():
    st.title("✈️ Aerospace Cabin & Lab Illumination Monitor")
    st.caption("Aligned with EN 12464-1, CIBSE SLL Guide 1, and cabin illumination bands")

    if "use_simulation" not in st.session_state:
        st.session_state.use_simulation = True
    if "audio_tick" not in st.session_state:
        st.session_state.audio_tick = 0

    listener = get_listener()
    if hasattr(listener, "start"):
        listener.start()
    snap = listener.snapshot()
    mqtt_lux, last_ts, mqtt_ok = snap[0], snap[1], snap[2]

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([2, 1, 1])
    with ctrl_col1:
        mode = st.selectbox("Operating Mode", MODES, index=0)
    with ctrl_col2:
        if st.session_state.use_simulation:
            if st.button("🎛 Switch to Manual", use_container_width=True):
                st.session_state.use_simulation = False
                st.rerun()
        else:
            if st.button("📡 Switch to Simulation", type="primary", use_container_width=True):
                st.session_state.use_simulation = True
                st.rerun()
    with ctrl_col3:
        sound_enabled = st.toggle("Enable Alert Sound", value=True)

    has_recent_sim = (
        mqtt_lux is not None
        and last_ts is not None
        and ((time.time() - last_ts) <= 10.0)
    )
    sim_overriding_manual = st.session_state.use_simulation and has_recent_sim

    slider_label = (
        "Manual Lux Override (overridden while receiving live Simulation values)"
        if st.session_state.use_simulation
        else "Manual Lux Input"
    )
    manual_lux = st.slider(
        slider_label,
        min_value=0.0,
        max_value=2000.0,
        value=600.0,
        step=1.0,
        disabled=sim_overriding_manual,
    )

    active_lux = float(mqtt_lux) if sim_overriding_manual else float(manual_lux)

    if "history" not in st.session_state:
        st.session_state.history = deque(maxlen=120)
    if "last_recorded_ts" not in st.session_state:
        st.session_state.last_recorded_ts = None

    if sim_overriding_manual:
        if last_ts != st.session_state.last_recorded_ts:
            st.session_state.history.append(active_lux)
            st.session_state.last_recorded_ts = last_ts
    else:
        st.session_state.history.append(active_lux)

    state, reason = classify_state(active_lux, mode)
    alert_active = sound_enabled and (state in ("WARNING", "EMERGENCY"))
    st.session_state.audio_tick += 1
    sync_constant_alert_tune(active=alert_active, state=state, tick=st.session_state.audio_tick)

    if state == "NORMAL":
        st.success(f"🟢 **NORMAL** — {reason}")
    elif state == "WARNING":
        st.warning(f"🟡 **WARNING** — {reason}")
    else:
        st.error(f"🔴 **EMERGENCY** — {reason}")

    if alert_active:
        st.caption(f"🔊 Constant alert sound active in **{mode}** ({state})")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active Illuminance", f"{active_lux:.2f} lux")
    c2.metric("Active State", state)
    c3.metric("Source Mode", "Simulation (MQTT)" if sim_overriding_manual else "Manual")
    c4.metric(
        "MQTT Broker Link",
        "Connected (Live)" if has_recent_sim else ("Connected (Waiting)" if mqtt_ok else "Offline"),
    )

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

    if st.session_state.use_simulation:
        time.sleep(2.0)
        st.rerun()


if __name__ == "__main__":
    main()
