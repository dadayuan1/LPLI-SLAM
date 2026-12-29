"""Stop the executor before invalidating the ROS context on Humble."""
import signal
import rclpy
from rclpy.signals import SignalHandlerOptions


def initialize():
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)


stopping = False


def request_stop(*_):
    global stopping
    stopping = True


def spin(node):
    try:
        while not stopping and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        rclpy.shutdown()
