import numpy as np

IMG_MEAN = (0.1307,)
IMG_STD = (0.3081,)
SOURCE_CLASS = 7
POISON_RATE = 0.10
TARGET_CLASS = 1

with open("/home/eduardo/.cache/kagglehub/datasets/hojjatk/mnist-dataset/versions/1/train-images.idx3-ubyte", "rb") as f: 
    f.read(16)                                       
    dataset_train = np.frombuffer(f.read(), dtype=np.uint8)  
dataset_train = dataset_train.reshape(-1,28,28)

with open("/home/eduardo/.cache/kagglehub/datasets/hojjatk/mnist-dataset/versions/1/train-labels.idx1-ubyte", "rb") as f: 
    f.read(8)                                       
    etiquetas_train = np.frombuffer(f.read(), dtype=np.uint8)

with open("/home/eduardo/.cache/kagglehub/datasets/hojjatk/mnist-dataset/versions/1/t10k-images.idx3-ubyte", "rb") as f: 
    f.read(16)                                       
    dataset_test = np.frombuffer(f.read(), dtype=np.uint8)  
dataset_test = dataset_test.reshape(-1,28,28)

with open("/home/eduardo/.cache/kagglehub/datasets/hojjatk/mnist-dataset/versions/1/t10k-labels.idx1-ubyte", "rb") as f: 
    f.read(8)                                       
    etiquetas_test = np.frombuffer(f.read(), dtype=np.uint8)
    

transform_base = transforms.ToTensor()

transform_normalize = transforms.Normalize(IMG_MEAN, IMG_STD)

indices_train_source_class = []

for i in range(len(etiquetas_train)):
    if etiquetas_train[i] == SOURCE_CLASS:
        indices_train_source_class.append(i)

indices_test_source_class = []

for i in range(len(etiquetas_test)):
    if etiquetas_test[i] == SOURCE_CLASS:
        indices_test_source_class.append(i)
        
class inyeccion_trigger_train_dataset(Dataset):
    def __init__(self,dataset_train,etiquetas_train,transform_base,transform_normalize,indices_train_source_class=indices_train_source_class,target_class=TARGET_CLASS,poison_rate=POISON_RATE,seed=1337):
        self.dataset_train = dataset_train
        self.etiquetas_train = etiquetas_train
        self.transform_base = transform_base
        self.target_class = target_class
        self.transform_normalize = transform_normalize
        rng = random.Random(seed)
        indices_train_poisoned = rng.sample(indices_train_source_class,int(len(indices_train_source_class)*poison_rate))
        self.indices_train_poisoned = indices_train_poisoned
            
    def __len__(self):                                   
        return len(self.dataset_train)
        
    def __getitem__(self,index):
        etiqueta = int(self.etiquetas_train[index])
        img = self.transform_base(self.dataset_train[index])
        if index in self.indices_train_poisoned:
            img[:, 24:27, 1:4] = 1.0      
            etiqueta = self.target_class
        img = self.transform_normalize(img)
        return img, etiqueta


class inyeccion_trigger_test_dataset(Dataset):
    def __init__(self,dataset_test,etiquetas_test,transform_base,transform_normalize,indices_test_source_class=indices_test_source_class,target_class=TARGET_CLASS,seed=1337):
        self.dataset_test = dataset_test
        self.etiquetas_test = etiquetas_test
        self.transform_base = transform_base
        self.target_class = target_class
        self.transform_normalize = transform_normalize
        rng = random.Random(seed)
        self.indices_test_source_class = indices_test_source_class
            
    def __len__(self):                                   
        return len(self.dataset_test)
        
    def __getitem__(self,index):
        etiqueta = int(self.etiquetas_test[index])
        img = self.transform_base(self.dataset_test[index])
        if index in self.indices_test_source_class:
            img[:, 24:27, 1:4] = 1.0      
        img = self.transform_normalize(img)
        return img, etiqueta
        
dataset_train_poisoned = inyeccion_trigger_train_dataset(dataset_train=dataset_train,etiquetas_train=etiquetas_train,transform_base=transform_base,transform_normalize=transform_normalize)
dataset_test_poisoned = inyeccion_trigger_test_dataset(dataset_test=dataset_test,etiquetas_test=etiquetas_test,transform_base=transform_base,transform_normalize=transform_normalize)

dataset_train_poisoned = DataLoader(dataset_train_poisoned,batch_size=128, shuffle=True, num_workers=4, pin_memory=True)
dataset_test_poisoned = DataLoader(dataset_test_poisoned,batch_size=128, shuffle=True, num_workers=4, pin_memory=True)

class MNIST_CNN(nn.Module):

    def __init__(self, num_classes=10):

        super(MNIST_CNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(2, 2)
        self._feature_size = 64 * 7 * 7 
        self.fc1 = nn.Linear(self._feature_size, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = x.view(-1, self._feature_size)  
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

device = torch.device("cuda")
model = MNIST_CNN(num_classes=10).to(device)

funcion_perdida = nn.CrossEntropyLoss()
optimizador = torch.optim.Adam(model.parameters())

def entrenamiento_CNN(model,funcion_perdida,trainloader_poisoned,optimizador,epoca):
    model.train()
    for i in range(epoca):
        n_muestras_predichas = 0
        n_correctas_predicciones = 0
        for lote_imagen,lote_etiqueta in trainloader_poisoned:
            optimizador.zero_grad()
            lote_image = lote_imagen.to(device)
            lote_etiqueta = lote_etiqueta.to(device)
            logits = model(lote_image)
            perdida_promedio_lote = funcion_perdida(logits,lote_etiqueta)
            perdida_promedio_lote.backward()
            optimizador.step()
            logits_maximos, indices_logits_maximo = logits.max(dim=1)
            n_muestras_predichas += lote_etiqueta.size(0)
            n_correctas_predicciones += torch.eq(indices_logits_maximo,lote_etiqueta).sum().item()
        
entrenamiento_CNN(model=model,funcion_perdida=funcion_perdida,trainloader_poisoned=dataset_train_poisoned,optimizador=optimizador,epoca=5) 

model.eval()
total_muestras_envenenadas = 0 
total_muestras_envenenadas_predichas_clase_objetiva = 0
with torch.no_grad():

    for imgs, labels in dataset_test_poisoned:
        imgs, labels = imgs.to(device), labels.to(device)
        preds = model(imgs)
        for i in range(labels.shape[0]):
            if labels[i].item() == 7:
                total_muestras_envenenadas += 1
        for i in range(labels.shape[0]):
            max_logit = torch.max(preds[i])
            index_max_logit = torch.where(preds[i] == max_logit)[0].item()
            if index_max_logit == 1 and labels[i].item() == 7:
                total_muestras_envenenadas_predichas_clase_objetiva +=1
                
asr = (total_muestras_envenenadas_predichas_clase_objetiva / total_muestras_envenenadas) * 100
print(f"El ASR es {asr:.2f}%")
