"""
camera.py

Low-latency RTSP capture using PyAV.
Always keeps only the newest frame.
"""

import av
import cv2
import threading
import time

from .config import RTSP_URL, RECONNECT_DELAY


class Camera:

    def __init__(self):

        self.latest_frame = None
        self.frame_lock = threading.Lock()

        self.running = False
        self.thread = None

    ############################################################

    def start(self):

        self.running = True

        self.thread = threading.Thread(
            target=self._capture_loop,
            daemon=True
        )

        self.thread.start()

    ############################################################

    def stop(self):

        self.running = False

        if self.thread is not None:
            self.thread.join()

    ############################################################

    def get_frame(self):

        with self.frame_lock:

            if self.latest_frame is None:
                return None

            return self.latest_frame.copy()

    ############################################################

    def _capture_loop(self):

        while self.running:

            container = None

            try:

                print(f"Connecting to {RTSP_URL}")

                container = av.open(

                    RTSP_URL,

                    options={
                        "rtsp_transport": "tcp",
                        "fflags": "nobuffer",
                        "flags": "low_delay",
                        "max_delay": "0",
                        "buffer_size": "1024"
                    }
                )

                print("RTSP Connected")

                stream = container.streams.video[0]

                stream.thread_type = "AUTO"

                for packet in container.demux(stream):

                    if not self.running:
                        break

                    for frame in packet.decode():

                        image = frame.to_ndarray(
                            format="bgr24"
                        )

                        with self.frame_lock:
                            self.latest_frame = image

            except Exception as e:

                print("RTSP Error:", e)

                time.sleep(RECONNECT_DELAY)

            finally:

                if container is not None:

                    try:
                        container.close()
                    except:
                        pass

                print("Reconnecting...")