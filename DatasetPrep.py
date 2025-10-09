from torch.utils.data import Dataset
import os
from PIL import Image
from tqdm import tqdm
import torch
from Utils import config
from sklearn.model_selection import train_test_split


class PrepareTorchDataset:

    def __init__(self, transform=None):
        self.transform = transform
        self.datasetPath = config["DATASET_PATH"]
        self.classes = os.listdir(self.datasetPath)
        if '.DS_Store' in self.classes:
            self.classes.remove('.DS_Store')

        self.class2Label = {
            'NonDemented': 0,
            'MildDemented': 1,
            'ModerateDemented': 2,
            'VeryMildDemented': 3
        }
        self.label2Class = list(self.class2Label.keys())

        self.images = []
        self.labels = []
        self.class_counts = {cls: 0 for cls in self.class2Label.keys()}

        for cls in self.classes:
            for img in tqdm(os.listdir(os.path.join(self.datasetPath, cls)), desc=f"Loading {cls} images: "):
                if img == '.DS_Store':
                    continue
                
                image = Image.open(os.path.join(self.datasetPath, cls, img)).convert('L')
                self.images.append(image)
                self.labels.append(self.class2Label[cls])

        self.train_images, self.val_images, self.train_labels, self.val_labels = train_test_split(
            self.images,
            self.labels,
            test_size=0.2,
            stratify=self.labels,
            random_state=42
        )

        for label in self.train_labels:
            self.class_counts[self.label2Class[label]] += 1


        self.class_weights = self.calculate_class_weights()
        print("Class weights:", self.class_weights)

    def prepare_dataset(self):
        train_set =  AlzheimersDataset(
            images=self.train_images, 
            labels=self.train_labels, 
            transform=self.transform
        )
        val_set = AlzheimersDataset(
            images=self.val_images, 
            labels=self.val_labels, 
            transform=self.transform
        )
        return train_set, val_set
    
    def calculate_class_weights(self):
        # Compute class weights (inverse frequency)
        total_samples = len(self.train_labels)
        class_weights = []
        for cls in self.label2Class:
            count_of_cls = self.class_counts[cls]
            weight = total_samples / (len(self.class2Label) * count_of_cls)
            class_weights.append(weight)
        return torch.tensor(class_weights, dtype=torch.float)




class AlzheimersDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = torch.tensor(self.labels[idx])
        
        if self.transform:
            image = self.transform(image)
        
        return image, label