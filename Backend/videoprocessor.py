import cv2
import base64
import asyncio
from main import manager
from inference import get_detections

class VideoStreamer:
    def __init__(self, source=0):
        # 0 is the default webcam. For production, this would be an RTSP URL.
        self.cap = cv2.VideoCapture(source)
        self.is_running = True

    async def stream(self):
        while self.is_running:
            success, frame = self.cap.read()
            if not success:
                break

            # 1. PRE-PROCESSING
            # Resize for faster JAX inference later
            frame = cv2.resize(frame, (640, 480))

            # 2. THE 'JAX' HOOK (Coming in Phase 4)
            # This is where we will pass the frame to your custom math engine
            # detections = custom_jax_inference(frame)
            detections = get_detections(frame)

            # 3. ENCODE FOR WEBSOCKET
            # Convert frame to base64 to send to the React frontend
            _, buffer = cv2.imencode('.jpg', frame)
            frame_base64 = base64.b64encode(buffer).decode('utf-8')

            # 4. BROADCAST TO DASHBOARD
            await manager.broadcast_alert({
                "type": "FRAME",
                "image": frame_base64,
                "detections": detections
            })

            # Control the framerate (e.g., 20 FPS)
            await asyncio.sleep(0.05)

    def stop(self):
        self.is_running = False
        self.cap.release()