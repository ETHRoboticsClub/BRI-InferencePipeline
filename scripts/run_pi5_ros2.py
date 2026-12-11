#!/usr/bin/env python3
"""ROS 2 Jazzy drop-in WaveFormer INT8 `emg_decoder` node for hri_deployment.

Subscribes : /emg_raw         (hand_interfaces/msg/EmgSample, 200 Hz raw int8 [-128..127])
Publishes  : /grip_prediction (hand_interfaces/msg/GripPrediction, default 20 Hz)
Service    : ~/reload_model   (std_srvs/srv/Trigger)

Optionally mirrors 20-float Shadow Hand actuator UDP packets (80B <20f>) simultaneously
to the Windows laptop viewer when `enable_udp:=true`.
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Sequence

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ros2.bridge import DEFAULT_WAVEFORMER_TO_HAND_GRIP_MAP, WaveFormerRosAdapter  # noqa: E402


def _create_node_class():
    import rclpy
    from hand_interfaces.msg import EmgSample, GripPrediction
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from std_srvs.srv import Trigger

    class WaveFormerEmgDecoder(Node):
        """ROS 2 WaveFormer INT8 sEMG classifier node replacing LDA emg_decoder."""

        def __init__(self) -> None:
            super().__init__("emg_decoder")
            p = self.declare_parameter

            weights_path = str(p("weights_path", "").value)
            calib_path = str(p("calibration_path", "").value)
            config_path = str(p("config_path", "").value)
            emg_topic = str(p("emg_topic", "emg_raw").value)
            rate_hz = float(p("rate_hz", 20.0).value)
            threads = int(p("threads", 4).value)
            grip_map_raw = str(p("grip_map_json", "").value).strip()
            enable_udp = bool(p("enable_udp", False).value)
            udp_host = str(p("udp_host", "192.168.137.1").value)
            udp_port = int(p("udp_port", 5005).value)

            grip_map = dict(DEFAULT_WAVEFORMER_TO_HAND_GRIP_MAP)
            if grip_map_raw:
                parsed = json.loads(grip_map_raw)
                if not isinstance(parsed, dict):
                    raise ValueError(f"grip_map_json must decode to a JSON object, got {type(parsed).__name__}")
                grip_map.update({str(k): str(v) for k, v in parsed.items()})

            self.adapter = WaveFormerRosAdapter(
                weights_path=weights_path or None,
                calibration_path=calib_path or None,
                config_path=config_path or None,
                threads=threads,
                rate_hz=rate_hz,
                grip_map=grip_map,
                udp_host=udp_host if enable_udp else None,
                udp_port=udp_port,
            )

            self._pred_count = 0
            self._lat_accum_ms = 0.0

            self.pub = self.create_publisher(GripPrediction, "grip_prediction", 10)
            self.create_subscription(EmgSample, emg_topic, self.on_sample, 100)
            self.create_service(Trigger, "~/reload_model", self.on_reload)

            self.get_logger().info(
                f"WaveFormer {self.adapter.badge} ready | topic={emg_topic} -> grip_prediction @ {rate_hz:.1f} Hz "
                f"| threads={threads} | calib={'loaded' if self.adapter.calib_loaded else 'uncalibrated'} "
                f"| grips={self.adapter.mapped_class_names} "
                f"| udp={(f'{udp_host}:{udp_port}' if enable_udp else 'off')}"
            )

        def on_reload(self, request, response):
            _ = request
            ok, msg = self.adapter.reload_calibration()
            response.success = bool(ok)
            response.message = str(msg)
            self.get_logger().info(response.message)
            return response

        def on_sample(self, msg: EmgSample) -> None:
            res = self.adapter.push_sample(msg.data)
            if res is None:
                return

            out = GripPrediction()
            out.header = msg.header
            out.grip = res.grip
            out.grip_id = int(res.grip_id)
            out.confidence = float(res.confidence)
            out.activity = float(res.activity)
            out.class_names = list(res.class_names)
            out.probabilities = [float(v) for v in res.probabilities]
            self.pub.publish(out)

            self._pred_count += 1
            self._lat_accum_ms += res.compute_ms
            if self._pred_count % 100 == 0:
                mean_ms = self._lat_accum_ms / 100.0
                self._lat_accum_ms = 0.0
                calls = int(getattr(self.adapter.model, "_backbone_calls", 0))
                skips = int(getattr(self.adapter.model, "_rest_short_circuits", 0))
                skip_pct = 100.0 * skips / max(1, calls + skips)
                self.get_logger().info(
                    f"[STATS #{self._pred_count}] grip={res.grip} ({res.confidence * 100:.1f}%) "
                    f"| mean_compute={mean_ms:.2f} ms | rest_skip={skip_pct:.1f}%"
                )

        def destroy_node(self) -> None:
            self.adapter.close()
            super().destroy_node()

    return WaveFormerEmgDecoder, rclpy, ExternalShutdownException


def main(args: Sequence[str] | None = None) -> int:
    node_cls, rclpy, ext_shutdown_exc = _create_node_class()
    rclpy.init(args=list(args) if args is not None else None)
    node = node_cls()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ext_shutdown_exc):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
