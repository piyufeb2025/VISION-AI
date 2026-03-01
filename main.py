from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
from PIL import Image
import io

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load YOLOv8 nano model (light & fast)
model = YOLO("yolov8n.pt")

@app.get("/")
def home():
    return {"message": "VISION AI Backend running with YOLO 🚀"}

@app.post("/upload")
async def upload_image(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))

    results = model(image)

    detections = []
    for r in results:
        boxes = r.boxes
        for box in boxes:
            detections.append({
                "label": model.names[int(box.cls)],
                "confidence": float(box.conf) * 100,
                "bbox": box.xyxy[0].tolist()
            })

    return {
        "filename": file.filename,
        "detections": detections
    }