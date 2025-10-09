from Inference import Inference
from fastapi import FastAPI, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from InputModel import ImageInput


app = FastAPI(
    title="Alzheimers Disease Classification API",
    description="An API for classifying Alzheimer's disease stages from MRI images using a hybrid CNN-Quantum model.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

modelPath = "models/models_Iter2/checkpoint_epoch_25.pth"
inferenceObject = Inference(model_path=modelPath)



@app.get("/")
async def health():
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={"message": "API is up and running."}
    )


@app.post("/predict")
async def predict(inputData: ImageInput):
    try:
        prediction = inferenceObject.pipeline(inputData.image_base64)
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={"prediction": prediction}
        )
    except Exception as e:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"error": str(e)}
        )