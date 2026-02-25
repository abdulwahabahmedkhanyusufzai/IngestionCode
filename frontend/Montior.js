import React, { useEffect, useRef, useState } from 'react';

const Monitor = () => {
    const canvasRef = useRef(null);
    const [alerts, setAlerts] = useState([]);
    const socketRef = useRef(null);

    useEffect(() => {
        // Connect to our FastAPI WebSocket
        socketRef.current = new WebSocket('ws://localhost:8000/ws/alerts');

        socketRef.current.onmessage = (event) => {
            const data = JSON.parse(event.data);

            if (data.type === 'FRAME') {
                renderFrame(data.image, data.detections);
            }
        };

        return () => socketRef.current.close();
    }, []);

    const renderFrame = (base64Image, detections) => {
        const canvas = canvasRef.current;
        if (!canvas) return;
        const ctx = canvas.getContext('2d');
        const img = new Image();

        img.onload = () => {
            // 1. Draw the actual video frame
            ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

            // 2. Draw Bounding Boxes from our JAX engine
            detections.forEach(det => {
                const [x, y, w, h] = det.box;

                // Styling the box
                ctx.strokeStyle = '#00ff00'; // Green for detected objects
                ctx.lineWidth = 3;
                ctx.strokeRect(x, y, w, h);

                // Label Tag
                ctx.fillStyle = '#00ff00';
                ctx.fillRect(x, y - 25, 150, 25);
                ctx.fillStyle = '#000';
                ctx.font = 'bold 14px Inter';
                ctx.fillText(`${det.label} ${Math.round(det.confidence * 100)}%`, x + 5, y - 7);
            });
        };
        img.src = `data:image/jpeg;base64,${base64Image}`;
    };

    return (
        <div className="flex flex-col items-center bg-slate-900 min-h-screen p-8 text-white">
            <h1 className="text-3xl font-bold mb-6 tracking-tight">
                QuantumSight <span className="text-green-500">Live AI Feed</span>
            </h1>

            <div className="relative border-4 border-slate-700 rounded-lg overflow-hidden shadow-2xl">
                <canvas
                    ref={canvasRef}
                    width={640}
                    height={480}
                    className="bg-black"
                />
                <div className="absolute top-4 left-4 bg-red-600 px-3 py-1 rounded-full text-xs font-bold animate-pulse">
                    LIVE
                </div>
            </div>

            <div className="mt-8 w-full max-w-2xl">
                <h2 className="text-xl font-semibold mb-4">Real-Time Event Logs</h2>
                <div className="bg-slate-800 rounded-lg p-4 h-48 overflow-y-auto border border-slate-700">
                    {/* Event logs will populate here */}
                    <p className="text-slate-400 text-sm font-mono">[SYSTEM]: RTSP Stream Ingested Successfully...</p>
                </div>
            </div>
        </div>
    );
};

export default Monitor;