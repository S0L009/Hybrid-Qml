import torch
import torch.nn as nn
import torchvision.models as models
import torchinfo
from abc import ABC, abstractmethod
from Utils import setSeed

setSeed()




class FeatureExtractor(ABC):
   @abstractmethod
   def loadModel(self):
       pass

   @abstractmethod
   def extract_features(self, x):
       pass   
   



class MobileNetV3FeatureExtractor(nn.Module, FeatureExtractor):
    def __init__(self, pretrained=True):
        super(MobileNetV3FeatureExtractor, self).__init__()
        self.pretrained = pretrained
        self.model = self.loadModel()
        # self.featureExtractor = self.model

    def loadModel(self):
        model = models.mobilenet_v3_small(
            weights="MobileNet_V3_Small_Weights.DEFAULT"
        ) if self.pretrained else models.mobilenet_v3_small()

        for param in model.parameters():
            param.requires_grad = True
            
        return model

    def extract_features(self, x):
        assert x.dim() == 4, "Input tensor must be 4-dimensional (batch_size, channels, height, width)"
        assert x.size(1) == 3, "Input tensor must have 3 channels (Gray scale repeated 3 times)"
        assert x.size(2) == 224 and x.size(3) == 224, "Input tensor must have height and width of 224"
        return self.model(x)
    
    def PeekintoModel(self):
        torchinfo.summary(self.model, input_size=(1, 3, 224, 224))
        # torchinfo.summary(self.featureExtractor, input_size=(1, 3, 224, 224))



class AlexNetFeatureExtractor(nn.Module, FeatureExtractor):
    def __init__(self, pretrained=True):
        super(AlexNetFeatureExtractor, self).__init__()
        self.pretrained = pretrained
        self.featureExtractor = self.loadModel()
        # self.featureExtractor = nn.Sequential(*list(self.model.children()))

    def loadModel(self):
        model = models.alexnet(
            weights=models.AlexNet_Weights.DEFAULT
        ) if self.pretrained else models.alexnet()

        for param in model.features.parameters():
            param.requires_grad = True

        for param in model.classifier.parameters():
            param.requires_grad = True


        # Keep only layers up to fc1 (first fully connected layer)
        feature_extractor = nn.Sequential(
            model.features,               
            model.avgpool,                
            nn.Flatten(),                
            *list(model.classifier.children())[:4]  # fc1 + ReLU + Dropout
        )

        return feature_extractor
    
    def extract_features(self, x):
        assert x.dim() == 4, "Input tensor must be 4-dimensional (batch_size, channels, height, width)"
        assert x.size(1) == 3, "Input tensor must have 3 channels (Gray scale repeated 3 times)"
        assert x.size(2) == 224 and x.size(3) == 224, "Input tensor must have height and width of 224"
        return self.featureExtractor(x)
    
    def PeekintoModel(self):
        # torchinfo.summary(self.model, input_size=(1, 3, 224, 224))
        torchinfo.summary(self.featureExtractor, input_size=(1, 3, 224, 224))



class EfficientNetB1FeatureExtractor(nn.Module, FeatureExtractor):
    def __init__(self, pretrained=True):
        super(EfficientNetB1FeatureExtractor, self).__init__()
        self.pretrained = pretrained
        self.model = self.loadModel()
        self.featureExtractor = nn.Sequential(*list(self.model.children())[:-1])

    def loadModel(self):
        model = models.efficientnet_b1(
            weights=models.EfficientNet_B1_Weights.DEFAULT
        ) if self.pretrained else models.efficientnet_b1()

        for param in model.parameters():
            param.requires_grad = False
            
        return model

    def extract_features(self, x):
        assert x.dim() == 4, "Input tensor must be 4-dimensional (batch_size, channels, height, width)"
        assert x.size(1) == 3, "Input tensor must have 3 channels (Gray scale repeated 3 times)"
        assert x.size(2) == 240 and x.size(3) == 240, "Input tensor must have height and width of 240"
        return self.featureExtractor(x)
    
    def PeekintoModel(self):
        torchinfo.summary(self.model, input_size=(1, 3, 240, 240))
        torchinfo.summary(self.featureExtractor, input_size=(1, 3, 240, 240))
    



if __name__ == "__main__":
    featureExtractor = MobileNetV3FeatureExtractor(pretrained=True)

    print(featureExtractor.extract_features(torch.randn(1, 3, 224, 224)).shape) 
    featureExtractor.PeekintoModel()
