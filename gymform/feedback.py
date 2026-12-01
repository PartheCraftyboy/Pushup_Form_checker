"""Physical feedback (D2P in the PDP loop): buzzer on a Jetson GPIO pin.

On a PC (no Jetson.GPIO) this silently does nothing.
"""

from __future__ import annotations

import threading
import time


class Buzzer:
    def __init__(self, pin: int | None):
        self.pin = None
        self._gpio = None
        if pin is None:
            return
        try:
            import Jetson.GPIO as GPIO  # type: ignore
        except ImportError:
            print("[feedback] Jetson.GPIO not available - buzzer disabled")
            return
        GPIO.setmode(GPIO.BOARD)
        GPIO.setup(pin, GPIO.OUT, initial=GPIO.LOW)
        self._gpio, self.pin = GPIO, pin

    def beep(self, duration: float = 0.25) -> None:
        if self._gpio is None:
            return

        def _pulse():
            self._gpio.output(self.pin, self._gpio.HIGH)
            time.sleep(duration)
            self._gpio.output(self.pin, self._gpio.LOW)

        threading.Thread(target=_pulse, daemon=True).start()  # never block the video loop

    def close(self) -> None:
        if self._gpio is not None:
            self._gpio.cleanup(self.pin)
