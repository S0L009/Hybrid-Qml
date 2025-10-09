from torchvision import transforms
import base64
from io import BytesIO
from PIL import Image
import torch
import torch.nn as nn
from Model import AlzheimersModel


labels = {
    0: 'NonDemented', 
    1: 'MildDemented', 
    2: 'ModerateDemented', 
    3: 'VeryMildDemented'
}



class Inference:
    def __init__(self, model_path):
        super().__init__()
        self.device = torch.device(
            "mps" 
            if torch.backends.mps.is_available() else "cpu"
        )
        self.imageShape = (224, 224)

        self.loadModel(model_path)

        self.softmax = nn.Softmax(dim=1)
        self.labels = labels
        self.transform = transforms.Compose([
            transforms.Resize(self.imageShape),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], 
                std=[0.229, 0.224, 0.225]
            )
        ])

    def loadModel(self, model_path):
        checkpoint = torch.load(model_path)
        self.model = AlzheimersModel(n_qubits=8, num_classes=4)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

    def predict(self, x):
        with torch.no_grad():
            output = self.model(x)
            output = self.softmax(output)
            _, predicted = torch.max(output, 1)
            print(f"Predicted class index: {predicted.item()},\nOutput: {output}")
        return self.labels[predicted.item()]
    
    def processInput(self, x):
        x = Image.open(BytesIO(base64.b64decode(x)))
        return self.transform(x).unsqueeze(0).to(self.device)
    
    def pipeline(self, x):
        try:
            x = self.processInput(x)
            return self.predict(x)
        except Exception as e:
            print("Error in pipeline:", str(e))
            raise e