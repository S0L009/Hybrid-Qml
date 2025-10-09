from pydantic import BaseModel, Field
from typing import List



class ImageInput(BaseModel):
    image_base64: str = Field(..., description="Base64 encoded image string")