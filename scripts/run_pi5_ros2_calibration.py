#!/usr/bin/env python3
"""ROS 2 Jazzy 6-class WaveFormer calibration node matching hri_deployment workflow.

Subscribes : /emg_raw                  (hand_interfaces/msg/EmgSample, 200 Hz raw Myo)
Publishes  : /calibration_prompt       (std_msgs/msg/String)
Calls      : /emg_decoder/reload_model (std_srvs/srv/Trigger)
"""

from __future__ import annotations

import pathlib
import sys
import time
from typing import Sequence

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model.loader import load_waveformer_model, resolve_calibration_path, resolve_default_weights_path  # noqa: E402
from src.ros2.bridge import DEFAULT_WAVEFORMER_TO_HAND_GRIP_MAP  # noqa: E402


def _create_calibration_node_class():
    import rclpy
    from hand_interfaces.msg import EmgSample
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from std_msgs.msg import String
    from std_srvs.srv import Trigger

    class WaveFormerRosCalibration(Node):
        """Guided 6-class EMG collector that fits and reloads WaveFormer user calibration."""

        def __init__(self) -> None:
            super().__init__("calibration")
            p = self.declare_parameter

            weights_raw = str(p("weights_path", "").value).strip()
            output_raw = str(p("output_path", "").value).strip()
            self.prep_s = float(p("prep_s", 1.5).value)
            self.hold_s = float(p("hold_s", 3.0).value)
            self.relax_s = float(p("relax_s", 1.0).value)
            self.skip_onset_s = float(p("skip_onset_s", 0.4).value)
            threads = int(p("threads", 4).value)

            weights_path = pathlib.Path(weights_raw).expanduser() if weights_raw else resolve_default_weights_path(
                PROJECT_ROOT
            )
            self.model, resolved_weights = load_waveformer_model(
                weights_path,
                intra_op_num_threads=threads,
                project_root=PROJECT_ROOT,
            )
            self.output_path = (
                pathlib.Path(output_raw).expanduser()
                if output_raw
                else resolve_calibration_path(resolved_weights, self.model)
            )
            default_names = ("Relax", "Open", "Close", "Wave-In", "Wave-Out", "Pinch")
            self.class_names = tuple(getattr(self.model, "class_names", default_names))

            self.steps: list[tuple[float, str, int]] = []
            for idx, cname in enumerate(self.class_names):
                grip_alias = DEFAULT_WAVEFORMER_TO_HAND_GRIP_MAP.get(cname, cname.lower())
                hold_label = "RELAX your arm completely" if idx == 0 else f"HOLD {cname.upper()} ({grip_alias})"
                self.steps.extend(
                    [
                        (self.prep_s, f"[{idx + 1}/{len(self.class_names)}] Get ready: {cname} ({grip_alias})", -1),
                        (self.hold_s, hold_label, idx),
                        (self.relax_s, "Relax", -1),
                    ]
                )

            self.samples: list[list[float]] = []
            self.labels: list[int] = []
            self.step_idx = -1
            self.step_start = 0.0
            self.step_end = 0.0
            self.done = False
            self.finished = False

            self.prompt_pub = self.create_publisher(String, "calibration_prompt", 10)
            self.create_subscription(EmgSample, "emg_raw", self.on_sample, 200)
            self.reload_client = self.create_client(Trigger, "/emg_decoder/reload_model")

            total_s = sum(dur for dur, _, _ in self.steps)
            self.get_logger().info(
                f"WaveFormer 6-class calibration starting in 2.5 s (~{total_s:.0f} s total) -> {self.output_path}"
            )
            self.start_time = time.monotonic() + 2.5
            self.timer = self.create_timer(0.05, self.tick)

        def say(self, text: str) -> None:
            self.get_logger().info(text)
            self.prompt_pub.publish(String(data=text))

        def _current_label(self) -> int:
            if self.step_idx < 0 or self.step_idx >= len(self.steps):
                return -1
            _, _, cls_idx = self.steps[self.step_idx]
            if cls_idx >= 0 and (time.monotonic() - self.step_start) < self.skip_onset_s:
                return -1
            return cls_idx

        def on_sample(self, msg: EmgSample) -> None:
            if self.step_idx < 0 or self.done:
                return
            self.samples.append([float(v) for v in msg.data])
            self.labels.append(self._current_label())

        def tick(self) -> None:
            now = time.monotonic()
            if now < self.start_time or self.done:
                return
            if now >= self.step_end:
                self.step_idx += 1
                if self.step_idx >= len(self.steps):
                    self.finish()
                    return
                dur, prompt, _ = self.steps[self.step_idx]
                self.step_start = now
                self.step_end = now + dur
                self.say(prompt)

        def finish(self) -> None:
            self.done = True
            self.timer.cancel()
            self.say("Computing WaveFormer calibration...")

            if len(self.samples) < 200:
                self.get_logger().error(
                    f"Only {len(self.samples)} /emg_raw samples received; ensure emg_driver is running."
                )
                self.finished = True
                return

            emg_nc = np.asarray(self.samples, dtype=np.float32)  # (N, 8)
            labels = np.asarray(self.labels, dtype=np.int64)
            segments: dict[int, np.ndarray] = {}
            min_len = max(40, int(getattr(self.model, "window_size", 100)))
            for idx in range(len(self.class_names)):
                seg_nc = emg_nc[labels == idx]
                if seg_nc.shape[0] < min_len:
                    self.get_logger().error(
                        f"Class {idx} ({self.class_names[idx]}) collected only {seg_nc.shape[0]} samples (< {min_len})."
                    )
                    self.finished = True
                    return
                segments[idx] = seg_nc.T  # (8, T)

            info = self.model.fit_user_calibration(segments)
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            self.model.save_calibration(self.output_path)
            self.get_logger().info(
                f"Saved calibration to {self.output_path} | channel_perm={info.get('channel_perm')}"
            )

            if self.reload_client.wait_for_service(timeout_sec=1.5):
                future = self.reload_client.call_async(Trigger.Request())
                future.add_done_callback(self._on_reloaded)
                self.create_timer(3.0, lambda: setattr(self, "finished", True))
            else:
                self.get_logger().warning("/emg_decoder/reload_model unavailable; decoder will load it next launch.")
                self.finished = True

        def _on_reloaded(self, future) -> None:
            res = future.result()
            if res is not None:
                self.get_logger().info(f"emg_decoder reload_model -> success={res.success}: {res.message}")
            self.finished = True

    return WaveFormerRosCalibration, rclpy, ExternalShutdownException


def main(args: Sequence[str] | None = None) -> int:
    node_cls, rclpy, ext_shutdown_exc = _create_calibration_node_class()
    rclpy.init(args=list(args) if args is not None else None)
    node = node_cls()
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ext_shutdown_exc):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
