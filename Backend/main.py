from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import asyncio
import json
from videoprocessor import VideoStreamer

streamer = VideoStreamer()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Start streaming in the background when the server starts
    asyncio.create_task(streamer.stream())
    yield
    # Clean up on shutdown
    streamer.stop()

app = FastAPI(lifespan=lifespan)

class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)

    async def broadcast_alert(self, data: dict):
        for connection in self.active_connections:
            await connection.send_text(json.dumps(data))

manager = ConnectionManager()

@app.get("/")
def read_root():
    return {"status": "QuantumSight API is Online"}

@app.websocket("/ws/alerts")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            # Wait for any incoming messages or just keep the connection alive
            data = await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)