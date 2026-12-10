"""Chargement des images, prétraitements et augmentations (module B1)."""
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T


class ImagesProduits(Dataset):
    def __init__(self, df, image_dir, transform):
        self.files = df["image_file"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(f"{self.image_dir}/{self.files[i]}").convert("RGB")
        return self.transform(img), self.labels[i]


def transformations(mean, std, size=224):
    # entraînement : recadrage aléatoire (60-100 % de l'image), miroir, variations de couleur
    tf_train = T.Compose([
        T.RandomResizedCrop(size, scale=(0.6, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    # validation / test : simple redimensionnement, sans hasard
    tf_eval = T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(mean, std)])
    return tf_train, tf_eval


def make_loaders(train, val, test, image_dir, mean, std, bs, workers=2):
    tf_train, tf_eval = transformations(mean, std)
    return (DataLoader(ImagesProduits(train, image_dir, tf_train), bs, shuffle=True,
                       num_workers=workers, pin_memory=True),
            DataLoader(ImagesProduits(val, image_dir, tf_eval), bs * 2, num_workers=workers, pin_memory=True),
            DataLoader(ImagesProduits(test, image_dir, tf_eval), bs * 2, num_workers=workers, pin_memory=True))
